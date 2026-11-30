"""Checks for the P3 scripts. The temp directory is deleted at the end."""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "P1"))
sys.path.insert(0, str(REPO_ROOT / "P3"))

from data.amr_data import FRAMES_PER_EPOCH, N_EPOCHS, campaign_of, load_splits
from model.pipeline import AREA
from extract_stats import extract_all_stats
from train_c1 import encode_inputs, evaluate_predictions, train_and_eval
from trust_check import TrustCheckerC4

SPLIT_PATH = REPO_ROOT / "P1" / "data" / "splits.json"
CASES_CSV = REPO_ROOT / "P1" / "data" / "cases.csv"


def write_case(cache_dir, case, params, solid_weight, radius, length):
    """One tiny cache in the make_cache layout, with a known answer.

    Four arm edges put the phi = 0 tips at `radius`. One cell has a straight
    phi = 0 cut of length `length`. Inner-node weights give solid area
    4 * solid_weight. Index 10 of every epoch except the last is junk, so a
    duplicated frame would show up as a wrong statistic.
    """
    angles = 0.125 + np.arange(4) * np.pi / 2
    direction = np.stack([np.cos(angles), np.sin(angles)], 1)
    inner = 250.0 + (radius - 10.0) * direction
    outer = 250.0 + (radius + 10.0) * direction
    corners = np.array([[0.0, 0.0], [length, 0.0], [0.0, length], [length, length]])
    pos = np.concatenate([inner, outer, corners], 0).astype(np.float32)
    weights = np.array([solid_weight] * 4 + [1.0] * 4 + [0.0] * 4, np.float64)
    phi_real = np.array([1, 1, 1, 1, -1, -1, -1, -1, -1, -1, 1, 1], np.float32)
    cells = np.full((1, 16), 8, np.int32)
    cells[0, :4] = [8, 9, 10, 11]
    edge_index = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], np.int32)
    out = os.path.join(cache_dir, campaign_of(case), case)
    os.makedirs(out, exist_ok=True)
    for e in range(N_EPOCHS):
        phi = np.repeat(phi_real[None], 11, 0)
        if e < N_EPOCHS - 1:
            phi[10] = 0.0
        np.savez(
            os.path.join(out, f"epoch_{e:03d}.npz"),
            pos=pos,
            cells=cells,
            edge_index=edge_index,
            weights=weights,
            phi=phi.astype(np.float32),
            params=np.asarray(params, np.float64),
            first_frame=np.int32(FRAMES_PER_EPOCH * e),
        )


def rows_for(data, case):
    mask = data["cases"] == case
    return data["X"][mask], data["Y"][mask], data["frames"][mask], data["splits"][mask]


def main():
    splits = load_splits(SPLIT_PATH)
    sizes = {k: len(splits[k]) for k in ("train", "val", "test", "outer")}
    assert sizes == {"train": 120, "val": 15, "test": 15, "outer": 20}, sizes
    assert AREA == 250000.0
    assert "lhs_000" in splits["train"] and "lhs_012" in splits["val"]
    box = np.array([[0.60, 0.0375, 0.5, 0.0], [0.90, 0.0625, 1.5, 300.0]], np.float32)
    encoded = encode_inputs(box)
    assert np.allclose(encoded[0], -1.0, atol=1e-5)
    assert np.allclose(encoded[1], 1.0, atol=1e-5)

    y = np.ones((4, 3), np.float32)
    early = evaluate_predictions(y, y.copy(), np.zeros(4, np.int32))
    assert np.isnan(early["solid_area"]["mape_t300_percent"])
    assert np.isnan(early["solid_area"]["mape_t10_300_percent"])

    cases = pd.read_csv(CASES_CSV).set_index("case")
    specs = {
        "lhs_000": {"split": "train", "solid_weight": 25.0, "radius": 40.0, "length": 10.0},
        "lhs_012": {"split": "val", "solid_weight": 50.0, "radius": 60.0, "length": 20.0},
    }

    tmp = tempfile.mkdtemp(prefix="p3_smoke_")
    try:
        empty_npz = os.path.join(tmp, "empty.npz")
        extract_all_stats(os.path.join(tmp, "no_cache"), str(SPLIT_PATH), empty_npz, skip_missing=True)
        empty = np.load(empty_npz)
        assert empty["X"].shape == (0, 4)
        empty.close()

        cache_dir = os.path.join(tmp, "cache")
        for case, spec in specs.items():
            params = cases.loc[case, ["delta", "epsilonM", "D"]].to_numpy(float)
            write_case(cache_dir, case, params, spec["solid_weight"], spec["radius"], spec["length"])

        data_path = os.path.join(tmp, "stats.npz")
        extract_all_stats(cache_dir, str(SPLIT_PATH), data_path, skip_missing=True)
        data = np.load(data_path)
        assert data["X"].shape == (2 * 301, 4)
        for case, spec in specs.items():
            x, y_case, frames, split_name = rows_for(data, case)
            assert len(frames) == 301
            assert np.array_equal(frames, np.arange(301))
            assert np.all(split_name == spec["split"])
            params = cases.loc[case, ["delta", "epsilonM", "D"]].to_numpy(float)
            assert np.allclose(x[:, :3], params)
            assert np.allclose(x[:, 3], frames)
            assert np.allclose(y_case[:, 0], 4.0 * spec["solid_weight"])
            assert np.allclose(y_case[:, 1], spec["radius"], atol=1e-3)
            assert np.allclose(y_case[:, 2], spec["length"], atol=1e-3)
        data.close()

        stride_path = os.path.join(tmp, "stride.npz")
        extract_all_stats(cache_dir, str(SPLIT_PATH), stride_path, stride=10, skip_missing=True)
        stride = np.load(stride_path)
        _, _, frames, _ = rows_for(stride, "lhs_000")
        assert np.array_equal(frames, np.arange(0, 301, 10))
        stride.close()

        out_dir = os.path.join(tmp, "outputs")
        results_dir = os.path.join(tmp, "results")
        train_and_eval(data_path, out_dir, results_dir, epochs=5, batch_size=64)
        assert os.path.isfile(os.path.join(out_dir, "c1_mlp.pt"))
        assert os.path.isfile(os.path.join(results_dir, "c1_val_parity.png"))
        with open(os.path.join(results_dir, "c1_metrics.json")) as fh:
            summary = json.load(fh)
        for model_name in ("ridge_baseline", "c1_mlp"):
            assert "val" in summary[model_name]
            assert "test" not in summary[model_name]
            assert "outer" not in summary[model_name]
            assert summary[model_name]["val"]["solid_area"]["rmse"] >= 0.0

        checker = TrustCheckerC4(os.path.join(out_dir, "c1_mlp.pt"))
        with np.load(os.path.join(cache_dir, campaign_of("lhs_000"), "lhs_000", "epoch_000.npz")) as sample:
            mesh = {k: np.array(sample[k]) for k in ("pos", "cells", "edge_index", "weights")}
            phi0 = np.array(sample["phi"][0])
        report = checker.check_frame(mesh, phi0, cases.loc["lhs_000", ["delta", "epsilonM", "D"]], 0)
        assert np.isclose(report["c2_stats"]["solid_area"], 100.0)
        assert np.isclose(report["c2_stats"]["tip_radius_mean"], 40.0, atol=1e-3)
        assert np.isclose(report["c2_stats"]["interface_length"], 10.0, atol=1e-3)

        checker.predict_c1 = lambda params, frame: np.array([100.0, 40.0, 10.0], np.float32)
        trusted = checker.check_frame(mesh, phi0, [0.7, 0.05, 1.0], 0)
        assert trusted["trusted"] is True
        assert trusted["rel_diff"]["solid_area"] < 1e-5

        params_012 = cases.loc["lhs_012", ["delta", "epsilonM", "D"]].to_numpy(float)
        mock_path = os.path.join(tmp, "trust.json")
        with open(mock_path, "w") as fh:
            json.dump(
                [
                    {
                        "case": "lhs_012",
                        "frame": 50,
                        "stats_pred": {"solid_fraction": 100.0 / AREA, "tip_radius_mean": 40.0},
                        "solid_iou": 0.91,
                        "phi_rmse_percent": 1.2,
                    },
                    {
                        "case": "lhs_012",
                        "frame": 100,
                        "stats_pred": {"solid_fraction": 110.0 / AREA, "tip_radius_mean": 40.0},
                        "solid_iou": 0.50,
                        "phi_rmse_percent": 8.0,
                    },
                    {
                        "case": "lhs_012",
                        "frame": 200,
                        "stats_pred": {"solid_fraction": 111.0 / AREA, "tip_radius_mean": 40.0},
                        "solid_iou": 0.40,
                        "phi_rmse_percent": 8.0,
                    },
                    {
                        "case": "lhs_000",
                        "frame": 300,
                        "stats_pred": {"solid_fraction": 0.0, "tip_radius_mean": 1.0},
                        "solid_iou": 0.1,
                        "phi_rmse_percent": 50.0,
                    },
                ],
                fh,
            )
        rows = checker.check_pipeline_json(mock_path, str(CASES_CSV))
        by_frame = {row["frame"]: row for row in rows if row["case"] == "lhs_012"}
        assert by_frame[100]["trusted"] is True
        assert np.isclose(by_frame[100]["rel_diff_solid_area"], 0.10)
        assert by_frame[200]["trusted"] is False
        assert abs(by_frame[200]["rel_diff_solid_area"] - 0.11) < 1e-6
        assert len(rows) == 4

        cal = checker.calibrate_thresholds(mock_path, str(CASES_CSV), str(SPLIT_PATH))
        low = next(row for row in cal if row["threshold"] == 0.05)
        assert low["n"] == 3
        assert low["n_trusted"] == 1 and low["n_flagged"] == 2
        assert np.isclose(low["trusted_solid_iou_mean"], 0.91)
        assert np.isclose(low["flagged_phi_rmse_mean"], 8.0)
        assert params_012.shape == (3,)
        print("smoke test ok")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
