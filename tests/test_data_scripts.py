"""Data retrieval scripts: JCAMP-DX parsing and processing (NIST), manifest alignment (IBM-MD)."""
import numpy as np
import pandas as pd
import pytest

from matformer.scripts.data import fetch_ibm_md, fetch_nist_webbook as nist


def _jcamp(xunits="1/CM", yunits="ABSORBANCE", state="gas", ys=None, x0=500.0, dx=2.0):
    ys = ys if ys is not None else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    lines = ["##TITLE=synthetic", "##JCAMP-DX=4.24", f"##STATE={state}", f"##XUNITS={xunits}",
             f"##YUNITS={yunits}", "##XFACTOR=1.0", "##YFACTOR=0.5", f"##DELTAX={dx}",
             f"##FIRSTX={x0}", f"##NPOINTS={len(ys)}", "##XYDATA=(X++(Y..Y))"]
    for i in range(0, len(ys), 5):
        lines.append(f"{x0 + i * dx:.3f} " + " ".join(str(v / 0.5) for v in ys[i:i + 5]))
    lines.append("##END=")
    return "\n".join(lines)


def test_parse_affn_line_start_x():
    header, x, y = nist.parse_jcamp(_jcamp())
    assert header["STATE"] == "gas"
    np.testing.assert_allclose(x, 500.0 + 2.0 * np.arange(10))
    np.testing.assert_allclose(y, np.arange(1, 11) / 10)


def test_process_interpolates_onto_grid_with_zero_outside():
    spec, meta = nist.process(_jcamp())
    assert spec.shape == (1791,) and meta["n_points"] == 10
    inside = (nist.GRID >= 500) & (nist.GRID <= 518)
    assert np.all(spec[~inside] == 0)
    np.testing.assert_allclose(spec[inside], np.interp(nist.GRID[inside], 500 + 2.0 * np.arange(10),
                                                        np.arange(1, 11) / 10))


def test_transmittance_and_micrometres_are_converted():
    ys = [90.0, 50.0, 10.0, 50.0, 90.0]  # percent transmittance
    header, x, y = nist.parse_jcamp(_jcamp("MICROMETERS", "TRANSMITTANCE", ys=ys, x0=2.5, dx=0.1))
    xw, yw = nist.to_absorbance_wavenumber(header, x, y)
    assert np.all(np.diff(xw) > 0) and xw[0] == pytest.approx(1e4 / 2.9)
    np.testing.assert_allclose(yw, -np.log10(np.array(ys[::-1]) / 100))


def test_condensed_phase_record_is_rejected():
    with pytest.raises(LookupError):
        nist.process(_jcamp(state="solid"))


def test_fingerprint():
    spec = np.zeros(1791)
    spec[100] = 2.0
    assert nist.fingerprint(spec) == {"fp_max": 2.0, "fp_sum": 2.0, "fp_argmax": 100}


def test_ibm_md_rows_follow_the_manifest(tmp_path):
    src = pd.DataFrame({"smiles": ["CCO", "CCN", "CCO", "CCC"], "formula": ["C2H6O", "C2H7N", "C2H6O", "C3H8"],
                        "spectra": [np.full(1791, i, dtype=np.float32) for i in range(4)]})
    src.to_pickle(tmp_path / "ir_data.pkl")
    man = pd.DataFrame({"row_idx": [0, 1, 2, 3], "smiles": ["CCC", "CCO", "CCO", "CCN"],
                        "split": ["train", "train", "excluded", "test"]})
    man.to_csv(tmp_path / "manifest.csv", index=False)
    fetch_ibm_md.build(tmp_path / "ir_data.pkl", tmp_path / "manifest.csv", tmp_path / "out.parquet")
    out = pd.read_parquet(tmp_path / "out.parquet")
    assert out["smiles"].tolist() == ["CCC", "CCO", "CCO", "CCN"]
    assert [row[0] for row in out["y"]] == [3.0, 0.0, 2.0, 1.0]  # k-th occurrence takes the k-th spectrum
    assert len(out["x"].iloc[0]) == 1791


def test_ibm_md_missing_smiles_fails(tmp_path):
    pd.DataFrame({"smiles": ["CCO"], "formula": ["C2H6O"], "spectra": [np.zeros(1791)]}).to_pickle(tmp_path / "p.pkl")
    pd.DataFrame({"row_idx": [0], "smiles": ["CCN"], "split": ["train"]}).to_csv(tmp_path / "m.csv", index=False)
    with pytest.raises(SystemExit):
        fetch_ibm_md.build(tmp_path / "p.pkl", tmp_path / "m.csv", tmp_path / "o.parquet")
