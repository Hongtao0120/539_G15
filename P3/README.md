# P3: C1 stats network, ridge baseline, and C4 trust check

The case split is `P1/data/splits.json`: 120 train, 15 val, 15 test, 20 outer.
`extract_stats.py` loads it with `data.amr_data.load_splits` and does not reshuffle.
Summary statistics come from `model.pipeline.field_stats` plus the phi = 0 contour length.

| File | Role |
| --- | --- |
| `extract_stats.py` | Reads `cache/<campaign>/<case>/epoch_*.npz` and writes solid area, tip radius, and interface length |
| `train_c1.py` | Degree-3 ridge baseline and the stats MLP |
| `trust_check.py` | Compares the MLP with stats of a predicted field, or with `run_case` JSON |
| `smoke_test.py` | Checks imports, a known solid area / tip radius / interface length, ridge + MLP training, and the trust thresholds |
| `results/` | Metrics and the val parity plot from a full 170-case run |

`P3/outputs/` is gitignored. That is where `stats_dataset.npz` and `c1_mlp.pt` go.

## Usage

```bash
python P3/smoke_test.py

python P3/extract_stats.py --cache_dir cache
# local subset, cases without epoch_000.npz are skipped
python P3/extract_stats.py --cache_dir cache --skip-missing

python P3/train_c1.py

python P3/trust_check.py --pipeline_json path/to/trust_check_inputs.json
python P3/trust_check.py --pipeline_json path/to/trust_check_inputs.json --calibrate
```

The cache is the one written by `P1/data/make_cache.py`. A full run is
`train_c1.py` for 250 epochs after every case in the split has been extracted.
`--skip-missing` is only for trying a few cases locally.
