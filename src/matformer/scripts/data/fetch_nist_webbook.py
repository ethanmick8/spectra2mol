"""Rebuild the NIST experimental IR set used in the paper from the NIST Chemistry WebBook.

The WebBook terms of use do not allow redistribution of the spectra, so the release ships a
manifest (WebBook ID, CAS number, SMILES, identity key, split labels and a fingerprint of the
processed spectrum) and this script, which downloads each record and reproduces the processed
parquet the models were trained on.

Usage (users):
    python -m matformer.scripts.data.fetch_nist_webbook fetch \
        --manifest splits/nist_webbook_manifest.csv --out data/smiles_ir/nist_webbook.parquet

    --limit N / --sample N   process only the first N / a random N records (for a quick check)
    --delay S                seconds between requests (default 1.0; please keep it polite)
    --cache DIR              raw JCAMP-DX files are kept here, so reruns do not download again

Processing per record (identical to the paper's file):
    1. download the first IR spectrum of the WebBook entry:
       https://webbook.nist.gov/cgi/cbook.cgi?JCAMP=<ID>&Index=0&Type=IR
    2. parse the JCAMP-DX XYDATA block; x of each value = x at the start of its line + i * DELTAX
       (times XFACTOR), y = value * YFACTOR
    3. MICROMETERS -> 1/CM (x' = 1e4 / x); TRANSMITTANCE -> ABSORBANCE (A = -log10 T, T clipped
       to >= 1e-6, T given in percent is divided by 100 first)
    4. linear interpolation onto 1,791 equally spaced wavenumbers from 400 to 3,982 cm^-1; grid
       points outside the measured range are set to 0. No normalization here (models min-max
       normalize each spectrum at load time).
    5. compare with the manifest fingerprint (max, sum, argmax of the processed spectrum) and
       report records that differ, e.g. because NIST revised an entry.

Usage (maintainers, builds the manifest from the processed file and the split manifests):
    python -m matformer.scripts.data.fetch_nist_webbook build-manifest \
        --processed IR_exp_data_filtered_v2.parquet --random splits/nist_random.csv \
        --scaffold splits/nist_scaffold.csv --out splits/nist_webbook_manifest.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

GRID = np.linspace(400.0, 3982.0, 1791)
URL = "https://webbook.nist.gov/cgi/cbook.cgi?JCAMP={id}&Index=0&Type=IR"
USER_AGENT = "nist-ir-retrieval/1.0 (research reproducibility script)"
NUM = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
ASDF = re.compile(r"[@A-Ia-iJ-Rj-rS-Zs%]")  # SQZ / DIF / DUP characters of compressed JCAMP

# fingerprint tolerances: relative to the spectrum maximum
TOL_MAX = 1e-4
TOL_SUM = 1e-3


# ───────────────────────────── JCAMP-DX ─────────────────────────────
def parse_jcamp(text: str) -> tuple[dict, np.ndarray, np.ndarray]:
    """Parse a single-block JCAMP-DX file with an AFFN (X++(Y..Y)) data table."""
    header: dict[str, str] = {}
    rows: list[tuple[float, list[float]]] = []
    in_data = False
    for raw in text.splitlines():
        line = raw.split("$$")[0].strip()  # $$ starts a comment
        if not line:
            continue
        if line.startswith("##"):
            key, _, val = line[2:].partition("=")
            key = key.strip().upper()
            in_data = key in ("XYDATA", "XYPOINTS")
            if key != "END":
                header[key] = val.strip()
            continue
        if in_data:
            if ASDF.search(line.replace("E", "").replace("e", "")):
                raise ValueError("compressed (ASDF) JCAMP data; install the `jcamp` package to read it")
            vals = [float(v) for v in NUM.findall(line)]
            if vals:
                rows.append((vals[0], vals[1:]))
    if not rows:
        raise ValueError("no XYDATA block")
    xf = float(header.get("XFACTOR", 1) or 1)
    yf = float(header.get("YFACTOR", 1) or 1)
    if header.get("XYDATA", "").replace(" ", "").upper().startswith("(XY..XY)"):
        flat = [v for x0, ys in rows for v in (x0, *ys)]
        x = np.asarray(flat[0::2]) * xf
        y = np.asarray(flat[1::2]) * yf
    else:
        dx = float(header["DELTAX"])
        x = np.array([(x0 + i * dx) * xf for x0, ys in rows for i in range(len(ys))])
        y = np.array([v for _, ys in rows for v in ys]) * yf
    return header, x, y


def to_absorbance_wavenumber(header: dict, x: np.ndarray, y: np.ndarray):
    xu = header.get("XUNITS", "").upper().replace(" ", "")
    yu = header.get("YUNITS", "").upper().replace(" ", "")
    if xu in ("MICROMETERS", "MICRONS", "UM"):
        x = 1e4 / x
    elif xu not in ("1/CM", "CM-1", "CM^-1"):
        raise ValueError(f"unhandled XUNITS {xu!r}")
    if yu.startswith("TRANSMITTANCE") or yu in ("%T", "T"):
        if np.nanmax(y) > 1.5:  # percent transmittance
            y = y / 100.0
        y = -np.log10(np.clip(y, 1e-6, None))
    elif yu != "ABSORBANCE":
        raise ValueError(f"unhandled YUNITS {yu!r}")
    order = np.argsort(x, kind="stable")
    return x[order], y[order]


def process(text: str) -> tuple[np.ndarray, dict]:
    header, x, y = parse_jcamp(text)
    if header.get("STATE", "").lower() not in ("gas", ""):
        # Every spectrum in the paper's set is a gas-phase absorbance spectrum. As of 2026-11-28,
        # five entries (C15980151, C150254, C22325275, C71001, C693072) list only a PNNL
        # condensed-phase spectrum at Index=0; their gas-phase spectra are no longer served.
        raise LookupError(f"WebBook now serves a {header.get('STATE')!r}-phase spectrum "
                          f"({header.get('ORIGIN', '')}); the gas-phase record used in the paper is unavailable")
    x, y = to_absorbance_wavenumber(header, x, y)
    spec = np.interp(GRID, x, y, left=0.0, right=0.0)
    meta = {
        "state": header.get("STATE", ""),
        "origin": header.get("ORIGIN", ""),
        "xunits": header.get("XUNITS", ""),
        "yunits": header.get("YUNITS", ""),
        "x_min": float(x.min()),
        "x_max": float(x.max()),
        "n_points": int(len(y)),
    }
    return spec, meta


def fingerprint(spec: np.ndarray) -> dict:
    return {"fp_max": float(spec.max()), "fp_sum": float(spec.sum()), "fp_argmax": int(spec.argmax())}


# ───────────────────────────── commands ─────────────────────────────
def build_manifest(a) -> None:
    df = pd.read_parquet(a.processed).reset_index(drop=True)
    rnd = pd.read_csv(a.random).set_index("row_idx")
    scf = pd.read_csv(a.scaffold).set_index("row_idx")
    assert len(rnd) == len(scf) == len(df), "split manifests and processed file disagree in length"
    assert (rnd["smiles"].values == df["smiles"].values).all(), "row order differs"
    fps = pd.DataFrame([fingerprint(np.asarray(y, dtype=float)) for y in df["y"]])
    out = pd.DataFrame({
        "row_idx": np.arange(len(df)),
        "nist_id": df["NIST_molecule"],
        "cas": df["CAS_NO"],
        "name": df["Name"],
        "smiles": df["smiles"],
        "inchikey_nostereo": rnd["key"].values,
        "split_random": rnd["split"].fillna("excluded").values,
        "split_scaffold": scf["split"].fillna("excluded").values,
        "excluded_reason": rnd["reason"].fillna("").values,
    })
    out = pd.concat([out, fps], axis=1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False, float_format="%.9g")
    blob = np.ascontiguousarray(np.stack([np.asarray(y, dtype=np.float64) for y in df["y"]]))
    meta = {
        "rows": len(out),
        "grid": "linspace(400, 3982, 1791) cm^-1, zero outside measured range",
        "sha256_y_float64": hashlib.sha256(blob.tobytes()).hexdigest(),
        "source_url": URL,
    }
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {a.out} ({len(out)} rows); sha256(y) = {meta['sha256_y_float64'][:16]}...")


def fetch(a) -> None:
    import requests

    man = pd.read_csv(a.manifest)
    if a.sample:
        man = man.sample(n=a.sample, random_state=a.seed).sort_values("row_idx")
    elif a.limit:
        man = man.head(a.limit)
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()
    sess.headers["User-Agent"] = USER_AGENT

    specs, metas, problems = [], [], []
    for k, r in enumerate(man.itertuples(index=False), 1):
        f = cache / f"{r.nist_id}_0.jdx"
        if not f.exists() or f.stat().st_size == 0:
            for attempt in range(3):
                try:
                    resp = sess.get(URL.format(id=r.nist_id), timeout=30)
                    resp.raise_for_status()
                    if "##TITLE" not in resp.text:
                        raise ValueError("response is not a JCAMP-DX file")
                    f.write_text(resp.text)
                    break
                except Exception as e:  # noqa: BLE001
                    err = e
                    time.sleep(a.delay * (attempt + 2))
            else:
                problems.append((r.row_idx, r.nist_id, f"download: {err!r}"))
                specs.append(np.full(len(GRID), np.nan))
                metas.append({})
                continue
            time.sleep(a.delay)
        try:
            spec, meta = process(f.read_text())
        except Exception as e:  # noqa: BLE001
            problems.append((r.row_idx, r.nist_id, f"parse: {e!r}"))
            specs.append(np.full(len(GRID), np.nan))
            metas.append({})
            continue
        fp = fingerprint(spec)
        scale = max(r.fp_max, 1e-12)
        d_max = abs(fp["fp_max"] - r.fp_max) / scale
        d_sum = abs(fp["fp_sum"] - r.fp_sum) / (scale * len(GRID))
        meta.update(d_max=d_max, d_sum=d_sum, argmax_ok=fp["fp_argmax"] == r.fp_argmax)
        if d_max > TOL_MAX or d_sum > TOL_SUM:
            problems.append((r.row_idx, r.nist_id, f"fingerprint: dmax={d_max:.2e} dsum={d_sum:.2e}"))
        specs.append(spec)
        metas.append(meta)
        if k % 100 == 0:
            print(f"{k}/{len(man)} processed, {len(problems)} problems", flush=True)

    out = man.drop(columns=[c for c in man.columns if c.startswith("fp_")]).reset_index(drop=True)
    out = pd.concat([out, pd.DataFrame(metas)], axis=1)
    out["x"] = [GRID.tolist()] * len(out)
    out["y"] = [s.tolist() for s in specs]
    out["flag"] = 0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False)

    ok = len(man) - len(problems)
    print(f"\n{ok}/{len(man)} records reproduce the manifest fingerprint; wrote {a.out}")
    if "d_max" in out:
        print(f"max relative deviation of spectrum maximum: {np.nanmax(out['d_max']):.2e}")
    for p in problems[:50]:
        print("  ", *p)
    if problems:
        pd.DataFrame(problems, columns=["row_idx", "nist_id", "problem"]).to_csv(
            Path(a.out).with_suffix(".problems.csv"), index=False)
    if a.check_sha and not a.limit and not a.sample:
        meta = json.loads(Path(a.manifest).with_suffix(".json").read_text())
        blob = np.ascontiguousarray(np.stack(specs).astype(np.float64))
        same = hashlib.sha256(blob.tobytes()).hexdigest() == meta["sha256_y_float64"]
        print("bit-identical to the paper's file:", same, "(fingerprint agreement is the criterion)")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-manifest")
    b.add_argument("--processed", required=True)
    b.add_argument("--random", required=True)
    b.add_argument("--scaffold", required=True)
    b.add_argument("--out", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--manifest", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--cache", default="nist_jcamp_cache")
    f.add_argument("--delay", type=float, default=1.0)
    f.add_argument("--limit", type=int, default=0)
    f.add_argument("--sample", type=int, default=0)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--check-sha", action="store_true")
    a = p.parse_args(argv)
    {"build-manifest": build_manifest, "fetch": fetch}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
