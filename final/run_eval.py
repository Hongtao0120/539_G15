"""End-to-end rollout evaluation (C2 + C3) and C4 trust-check calibration."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "P1"))
sys.path.insert(0, str(REPO_ROOT / "P3"))

from data.amr_data import campaign_of, load_splits
from model.pipeline import load_model, run_case
from trust_check import TrustCheckerC4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=str(REPO_ROOT / "cache"))
    parser.add_argument("--model-dir", default=str(REPO_ROOT / "P1" / "model" / "weights"))
    parser.add_argument("--split-path", default=str(REPO_ROOT / "P1" / "data" / "splits.json"))
    parser.add_argument("--cases-csv", default=str(REPO_ROOT / "P1" / "data" / "cases.csv"))
    parser.add_argument("--c1-ckpt", default=str(REPO_ROOT / "P3" / "outputs" / "c1_mlp.pt"))
    parser.add_argument("--out-json", default=str(REPO_ROOT / "final" / "trust_check_inputs.json"))
    parser.add_argument("--cal-out", default=str(REPO_ROOT / "P3" / "results" / "c4_calibration.json"))
    parser.add_argument("--splits", nargs="+", default=["val", "test", "outer"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ae, stepper, mean, std = load_model(args.model_dir, device)
    splits = load_splits(args.split_path)

    all_results = []
    skipped = 0
    for split in args.splits:
        for case in splits[split]:
            cache_path = os.path.join(args.cache_dir, campaign_of(case), case, "epoch_000.npz")
            if not os.path.exists(cache_path):
                skipped += 1
                continue

            rows, timing = run_case(ae, stepper, mean, std, args.cache_dir, case, device)
            for row in rows:
                row["split"] = split
                all_results.append(row)

            last = rows[-1]
            print(
                f"[{split}] {case} | time: {timing['total']:.2f}s | "
                f"t=300 IoU: {last['solid_iou']:.4f} | phi RMSE: {last['phi_rmse_percent']:.2f}%"
            )

    if not all_results:
        raise SystemExit(f"No cached cases found under {args.cache_dir}")

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved {len(all_results)} rows to {out_path} (skipped {skipped} uncached cases)")

    print("\n=== Summary at t=300 ===")
    for split in args.splits:
        t300 = [r for r in all_results if r["split"] == split and r["frame"] == 300]
        if not t300:
            continue
        rmses = [r["phi_rmse_percent"] for r in t300]
        ious = [r["solid_iou"] for r in t300]
        print(
            f"  {split:5s} ({len(t300):2d} cases) | phi RMSE med={np.median(rmses):.2f}%, "
            f"max={np.max(rmses):.2f}% | solid IoU med={np.median(ious):.4f}, min={np.min(ious):.4f}"
        )

    checker = TrustCheckerC4(args.c1_ckpt)
    cal = checker.calibrate_thresholds(str(out_path), args.cases_csv, args.split_path)
    cal_path = Path(args.cal_out)
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    cal_path.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    print(f"\nSaved C4 calibration to {cal_path}")


if __name__ == "__main__":
    main()
