# Split manifests

Molecule-grouped train / val / test assignments for every source row of the datasets used in
the paper, built by `src/matformer/scripts/data/make_splits.py` (seed 42). The data module
reads these files directly (`data.split_manifest`, `.csv`, `.csv.gz` or `.parquet`); the
copies on the cluster PVC (`/app/data/smiles_ir/splits/*.parquet`) are identical.

| file | source parquet (rows) | split | train / val / test molecules |
|---|---|---|---|
| `nist_random.csv` | `IR_exp_data_filtered_v2` (3,994) | random 80/10/10 by molecule | 3,112 / 389 / 388 |
| `nist_scaffold.csv` | `IR_exp_data_filtered_v2` (3,994) | Bemis–Murcko scaffold, largest groups to train | 3,129 / 375 / 385 |
| `ibm_md_excl_nist.csv.gz` | `IR_sim_data_isolated` (633,748) | random 90/5/5; every NIST molecule removed | 570,224 / 31,679 / 31,679 |
| `qm9s_excl_nist.csv.gz` | `IR_qm9s_data` (129,817) | random 80/10/10; NIST molecules and flag −1 removed | 98,240 / 12,280 / 12,280 |

Columns: `row_idx` (row in the source parquet), `smiles` (as in the source), `inchikey_nostereo`
(identity key: standardised molecule, InChIKey without stereo layers — `utils/chem_identity.py`),
`split` (`train`/`val`/`test`/`excluded`), `reason` (exclusion reason: `duplicate` = another
spectrum of the same molecule was kept, `overlap:<manifest>` = molecule in that dataset,
`flag` = source flag −1, `invalid` = unparseable SMILES), `scaffold` (scaffold split only).
The `.json` files hold the counts flow and build settings.
