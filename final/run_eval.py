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

METRIC_KEYS = (
    "solid_iou",
    "solid_area_error_percent",
    "tip_error_cells",
    "phi_rel_l2_percent",
    "phi_rmse_percent",
)
SUMMARY_FRAMES = (100, 200, 300)
DIAGNOSTIC_CASES = ("fg_25", "fg_29")
C4_THRESHOLDS = (0.05, 0.10)


def _agg(values):
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _t300_row(row):
    out = {"case": row["case"], "split": row["split"], "frame": int(row["frame"])}
    for key in METRIC_KEYS:
        out[key] = float(row[key])
    return out


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def build_eval_summary(all_results, timings, skipped, splits, checker, out_json, cases_csv):
    """Compact rollout and trust-check numbers for the three evaluation splits."""
    summary = {
        "cases_evaluated": {},
        "skipped": int(skipped),
        "rollout_seconds_per_case_mean": {},
        "by_frame": {},
        "t300_cases": {},
        "c4": {},
    }
    for split in splits:
        ran = [t for t in timings if t["split"] == split]
        summary["cases_evaluated"][split] = len(ran)
        summary["rollout_seconds_per_case_mean"][split] = (
            float(np.mean([t["seconds"] for t in ran])) if ran else None
        )

    for frame in SUMMARY_FRAMES:
        summary["by_frame"][str(frame)] = {}
        for split in splits:
            rows = [r for r in all_results if r["split"] == split and r["frame"] == frame]
            if not rows:
                continue
            summary["by_frame"][str(frame)][split] = {
                key: _agg([r[key] for r in rows]) for key in METRIC_KEYS
            }

    t300 = [r for r in all_results if r["frame"] == 300]
    by_case = {r["case"]: r for r in t300}
    for case in DIAGNOSTIC_CASES:
        summary["t300_cases"][case] = _t300_row(by_case[case]) if case in by_case else None

    # Lowest solid IoU at t=300. That is the proposal's main overlap metric.
    worst = {}
    for split in splits:
        rows = [r for r in t300 if r["split"] == split]
        if not rows:
            continue
        worst[split] = _t300_row(min(rows, key=lambda r: (r["solid_iou"], -r["phi_rmse_percent"])))
    summary["t300_cases"]["worst_per_split"] = worst

    case_split = {case: split for split, names in splits.items() for case in names}
    for thr in C4_THRESHOLDS:
        checker.thresholds = np.asarray([thr, thr, checker.thresholds[2]], dtype=np.float32)
        checked = checker.check_pipeline_json(str(out_json), cases_csv)
        by_split = {}
        for split in splits:
            rows = [r for r in checked if case_split.get(r["case"]) == split]
            flagged = [r for r in rows if not r["trusted"]]
            by_split[split] = {
                "n_trusted": len(rows) - len(flagged),
                "n_flagged": len(flagged),
                "flagged": [{"case": r["case"], "frame": int(r["frame"])} for r in flagged],
            }
        summary["c4"][f"{thr:.2f}"] = by_split
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=str(REPO_ROOT / "cache"))
    parser.add_argument("--model-dir", default=str(REPO_ROOT / "P1" / "model" / "weights"))
    parser.add_argument("--split-path", default=str(REPO_ROOT / "P1" / "data" / "splits.json"))
    parser.add_argument("--cases-csv", default=str(REPO_ROOT / "P1" / "data" / "cases.csv"))
    parser.add_argument("--c1-ckpt", default=str(REPO_ROOT / "P3" / "outputs" / "c1_mlp.pt"))
    parser.add_argument("--out-json", default=str(REPO_ROOT / "final" / "trust_check_inputs.json"))
    parser.add_argument("--cal-out", default=str(REPO_ROOT / "P3" / "results" / "c4_calibration.json"))
    parser.add_argument("--summary-out", default=str(REPO_ROOT / "final" / "eval_summary.json"))
    parser.add_argument("--splits", nargs="+", default=["val", "test", "outer"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ae, stepper, mean, std = load_model(args.model_dir, device)
    splits = load_splits(args.split_path)

    all_results = []
    timings = []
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
            timings.append({"split": split, "case": case, "seconds": float(timing["total"])})

            last = rows[-1]
            print(
                f"[{split}] {case} | time: {timing['total']:.2f}s | "
                f"t=300 IoU: {last['solid_iou']:.4f} | phi RMSE: {last['phi_rmse_percent']:.2f}%"
            )

    if not all_results:
        raise SystemExit(f"No cached cases found under {args.cache_dir}")

    out_path = Path(args.out_json)
    _write_json(out_path, all_results)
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
    summary = build_eval_summary(
        all_results, timings, skipped, {name: splits[name] for name in args.splits},
        checker, out_path, args.cases_csv,
    )
    _write_json(args.summary_out, summary)
    print(f"Saved eval summary to {args.summary_out}")

    cal = checker.calibrate_thresholds(str(out_path), args.cases_csv, args.split_path)
    _write_json(args.cal_out, cal)
    print(f"Saved C4 calibration to {args.cal_out}")


if __name__ == "__main__":
    main()
