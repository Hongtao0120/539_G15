"""C4 Trust Check: compares C1 stats MLP against statistics extracted from C2's predicted fields."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "P1"))
sys.path.insert(0, str(REPO_ROOT / "P3"))

from data.amr_data import load_splits
from model.pipeline import AREA, field_stats
from extract_stats import compute_interface_length
from train_c1 import StatsMLP, encode_inputs


class TrustCheckerC4:
    def __init__(self, ckpt_path, rel_thresholds=(0.10, 0.10, 0.15)):
        """
        rel_thresholds: maximum allowed relative difference (solid_area, tip_radius_mean, interface_length)
        between C1 MLP and C2 field stats before flagging a prediction as unreliable.
        """
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model = StatsMLP(in_dim=4, hidden_dim=128, depth=3, out_dim=3)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.y_mean = ckpt["y_mean"]
        self.y_std = ckpt["y_std"]
        self.thresholds = np.asarray(rel_thresholds, dtype=np.float32)

    @torch.no_grad()
    def predict_c1(self, params, frame):
        """Predict [solid_area, tip_radius_mean, interface_length] from (delta, epsilonM, D, t)."""
        p = np.asarray(params, dtype=np.float64).reshape(-1)
        x_raw = np.array([[p[0], p[1], p[2], float(frame)]], dtype=np.float32)
        x_norm = torch.from_numpy(encode_inputs(x_raw))
        pred = self.model(x_norm).numpy() * self.y_std + self.y_mean
        return pred[0]

    def check_frame(self, mesh, phi_pred, params, frame):
        """Run C4 trust check directly on a predicted AMR mesh frame (mesh, phi_pred)."""
        c1_stats = self.predict_c1(params, frame)
        fstats = field_stats(mesh, phi_pred)
        c2_stats = np.array(
            [
                fstats["solid_fraction"] * AREA,
                fstats["tip_radius_mean"],
                compute_interface_length(
                    mesh["pos"].astype(np.float64),
                    mesh["cells"].astype(np.int64),
                    np.asarray(phi_pred, dtype=np.float64),
                ),
            ],
            dtype=np.float32,
        )

        rel_diff = np.abs(c2_stats - c1_stats) / np.maximum(np.abs(c1_stats), 1e-6)
        trusted = bool(np.all(rel_diff <= self.thresholds))
        return {
            "trusted": trusted,
            "c1_stats": {
                "solid_area": float(c1_stats[0]),
                "tip_radius_mean": float(c1_stats[1]),
                "interface_length": float(c1_stats[2]),
            },
            "c2_stats": {
                "solid_area": float(c2_stats[0]),
                "tip_radius_mean": float(c2_stats[1]),
                "interface_length": float(c2_stats[2]),
            },
            "rel_diff": {
                "solid_area": float(rel_diff[0]),
                "tip_radius_mean": float(rel_diff[1]),
                "interface_length": float(rel_diff[2]),
            },
        }

    def _area_tip_rel_diff(self, params, frame, solid_fraction, tip_radius):
        c1 = self.predict_c1(params, frame)
        diff_area = abs(float(solid_fraction) * AREA - c1[0]) / max(abs(float(c1[0])), 1e-6)
        diff_tip = abs(float(tip_radius) - c1[1]) / max(abs(float(c1[1])), 1e-6)
        return diff_area, diff_tip

    def check_pipeline_json(self, json_path, cases_csv):
        """Compare C1 with stats_pred rows from model.pipeline.run_case.

        Those rows have solid_fraction and tip_radius_mean. Interface length is
        not in that JSON, so only the first two thresholds are applied.
        """
        cases_df = pd.read_csv(cases_csv).set_index("case")
        with open(json_path) as fh:
            records = json.load(fh)

        results = []
        for rec in records:
            case = rec["case"]
            frame = rec["frame"]
            params = cases_df.loc[case, ["delta", "epsilonM", "D"]].to_numpy(float)
            diff_area, diff_tip = self._area_tip_rel_diff(
                params, frame, rec["stats_pred"]["solid_fraction"], rec["stats_pred"]["tip_radius_mean"]
            )
            trusted = (diff_area <= self.thresholds[0]) and (diff_tip <= self.thresholds[1])
            results.append(
                {
                    "case": case,
                    "frame": frame,
                    "trusted": bool(trusted),
                    "rel_diff_solid_area": float(diff_area),
                    "rel_diff_tip_radius": float(diff_tip),
                }
            )
        return results

    def calibrate_thresholds(
        self, json_path, cases_csv, split_path, candidates=(0.05, 0.10, 0.15, 0.20, 0.30)
    ):
        """Sweep one relative threshold on the validation cases in a run_case JSON.

        A frame is trusted when both the solid-area and tip-radius relative
        errors are within the candidate. Means of solid_iou and phi_rmse_percent
        are reported separately for trusted and flagged frames.
        """
        val_cases = set(load_splits(split_path)["val"])
        cases_df = pd.read_csv(cases_csv).set_index("case")
        with open(json_path) as fh:
            records = json.load(fh)

        scored = []
        for rec in records:
            if rec["case"] not in val_cases:
                continue
            params = cases_df.loc[rec["case"], ["delta", "epsilonM", "D"]].to_numpy(float)
            diff_area, diff_tip = self._area_tip_rel_diff(
                params, rec["frame"], rec["stats_pred"]["solid_fraction"], rec["stats_pred"]["tip_radius_mean"]
            )
            scored.append(
                {
                    "diff_area": diff_area,
                    "diff_tip": diff_tip,
                    "solid_iou": rec.get("solid_iou"),
                    "phi_rmse_percent": rec.get("phi_rmse_percent"),
                }
            )

        def _mean(rows, key):
            vals = [r[key] for r in rows if r[key] is not None]
            return float(np.mean(vals)) if vals else None

        summary = []
        for thr in candidates:
            trusted = [r for r in scored if r["diff_area"] <= thr and r["diff_tip"] <= thr]
            flagged = [r for r in scored if not (r["diff_area"] <= thr and r["diff_tip"] <= thr)]
            summary.append(
                {
                    "threshold": float(thr),
                    "n": len(scored),
                    "n_trusted": len(trusted),
                    "n_flagged": len(flagged),
                    "trusted_solid_iou_mean": _mean(trusted, "solid_iou"),
                    "flagged_solid_iou_mean": _mean(flagged, "solid_iou"),
                    "trusted_phi_rmse_mean": _mean(trusted, "phi_rmse_percent"),
                    "flagged_phi_rmse_mean": _mean(flagged, "phi_rmse_percent"),
                }
            )
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", default=str(REPO_ROOT / "P3" / "outputs" / "c1_mlp.pt"))
    parser.add_argument("--pipeline_json", default=None, help="run_case rows, or trust_check_inputs.json")
    parser.add_argument("--cases_csv", default=str(REPO_ROOT / "P1" / "data" / "cases.csv"))
    parser.add_argument("--split_path", default=str(REPO_ROOT / "P1" / "data" / "splits.json"))
    parser.add_argument("--calibrate", action="store_true", help="Sweep thresholds on the validation cases")
    args = parser.parse_args()

    checker = TrustCheckerC4(args.ckpt_path)
    if args.pipeline_json and args.calibrate:
        out = checker.calibrate_thresholds(args.pipeline_json, args.cases_csv, args.split_path)
        print(json.dumps(out, indent=2))
    elif args.pipeline_json:
        out = checker.check_pipeline_json(args.pipeline_json, args.cases_csv)
        print(json.dumps(out[:5], indent=2))
    else:
        print("lhs_082 t=300:", checker.predict_c1([0.8475, 0.054375, 1.405], 300))
