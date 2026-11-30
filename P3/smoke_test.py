"""Zero-data check for the P3 scripts. The temp directory is deleted at the end."""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "P1"))
sys.path.insert(0, str(REPO_ROOT / "P3"))

from data.amr_data import load_splits, norm_params
from model.pipeline import AREA, field_stats
from extract_stats import compute_interface_length, extract_all_stats
from train_c1 import evaluate_predictions, train_and_eval
from trust_check import TrustCheckerC4

SPLIT_PATH = REPO_ROOT / "P1" / "data" / "splits.json"
CASES_CSV = REPO_ROOT / "P1" / "data" / "cases.csv"


def main():
    sizes = {k: len(v) for k, v in load_splits(SPLIT_PATH).items() if k != "flags"}
    assert sizes == {"train": 120, "val": 15, "test": 15, "outer": 20}, sizes
    assert AREA == 250000.0
    assert norm_params(np.array([[0.75, 0.05, 1.0]])).shape == (1, 3)

    tmp = tempfile.mkdtemp(prefix="p3_smoke_")
    try:
        y = np.ones((4, 3), np.float32)
        early = evaluate_predictions(y, y.copy(), np.zeros(4, np.int32))
        assert np.isnan(early["solid_area"]["mape_t300_percent"])
        assert np.isnan(early["solid_area"]["mape_t10_300_percent"])

        empty_cache = os.path.join(tmp, "cache")
        os.makedirs(empty_cache)
        empty_npz = os.path.join(tmp, "empty.npz")
        extract_all_stats(empty_cache, str(SPLIT_PATH), empty_npz, skip_missing=True)
        empty = np.load(empty_npz)
        assert empty["X"].shape == (0, 4)

        rng = np.random.default_rng(539)
        n_train, n_val = 24, 8
        n = n_train + n_val
        delta = rng.uniform(0.6, 0.9, n)
        eps = rng.uniform(0.0375, 0.0625, n)
        diff = rng.uniform(0.5, 1.5, n)
        frames = rng.choice([0, 10, 50, 300], n).astype(np.int32)
        X = np.column_stack([delta, eps, diff, frames]).astype(np.float32)
        Y = np.column_stack(
            [
                1000 + 5000 * delta + 10 * frames,
                20 + 80 * delta + 0.05 * frames,
                50 + 40 * eps + 0.2 * frames,
            ]
        ).astype(np.float32)
        data_path = os.path.join(tmp, "stats_dataset.npz")
        np.savez_compressed(
            data_path,
            X=X,
            Y=Y,
            cases=np.array(["syn"] * n),
            splits=np.array(["train"] * n_train + ["val"] * n_val),
            frames=frames,
        )
        out_dir = os.path.join(tmp, "outputs")
        results_dir = os.path.join(tmp, "results")
        train_and_eval(data_path, out_dir, results_dir, epochs=5, batch_size=8)
        assert os.path.isfile(os.path.join(out_dir, "c1_mlp.pt"))
        assert os.path.isfile(os.path.join(results_dir, "c1_metrics.json"))
        assert os.path.isfile(os.path.join(results_dir, "c1_val_parity.png"))

        checker = TrustCheckerC4(os.path.join(out_dir, "c1_mlp.pt"))
        mesh = {
            "pos": np.array([[200.0, 200.0], [300.0, 200.0], [200.0, 300.0], [300.0, 300.0]]),
            "cells": np.array([[0, 1, 2, 3]], np.int64),
            "edge_index": np.array([[0, 1, 2, 3], [1, 0, 3, 2]], np.int64),
            "weights": np.full(4, 2500.0),
        }
        phi = np.array([-1.0, 1.0, -1.0, 1.0])
        assert "solid_fraction" in field_stats(mesh, phi)
        assert compute_interface_length(mesh["pos"], mesh["cells"], phi) > 0
        report = checker.check_frame(mesh, phi, [0.75, 0.05, 1.0], 300)
        assert isinstance(report["trusted"], bool)
        assert set(report["rel_diff"]) == {"solid_area", "tip_radius_mean", "interface_length"}

        mock_path = os.path.join(tmp, "trust.json")
        with open(mock_path, "w") as fh:
            json.dump(
                [
                    {
                        "case": "lhs_012",
                        "frame": 300,
                        "stats_pred": {"solid_fraction": 0.18, "tip_radius_mean": 80.0},
                        "solid_iou": 0.9,
                        "phi_rmse_percent": 2.0,
                    }
                ],
                fh,
            )
        rows = checker.check_pipeline_json(mock_path, str(CASES_CSV))
        assert rows and isinstance(rows[0]["trusted"], bool)
        assert "rel_diff_solid_area" in rows[0]
        cal = checker.calibrate_thresholds(mock_path, str(CASES_CSV), str(SPLIT_PATH))
        assert cal and cal[0]["n"] == 1
        assert cal[0]["n_trusted"] + cal[0]["n_flagged"] == 1
        print("smoke test ok")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
