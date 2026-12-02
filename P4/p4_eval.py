"""P4 evaluation: autoregressive rollout of the trained CNN, scored on the finite element nodes.

Follows the controlled comparison in the proposal: starting from the initial state (t=0) the
CNN predicts one snapshot per step for up to 300 steps; its prediction on the 256x256 grid is
sampled back onto the FE nodes of the reference mesh of that snapshot, and every metric is
computed there with the solver's integration weights (the same nodes the GNN is scored on).

Metrics at t = 100, 200, 300 (default):
  * area-weighted IoU of the solid region phi > 0   (main metric)
  * solid area error (absolute and % of the reference area)
  * dendrite tip position error
plus rollout wall-clock time and (optionally) speed-up versus the FE solver.

    python P4/p4_eval.py                              # test + outer sets
    python P4/p4_eval.py --splits test --max-cases 2  # quick check

Per the proposal, run on test/outer ONCE with the checkpoint chosen on the validation set.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from p4 import load_stepper
from p4_data import (DOMAIN, GRID, find_case_dir, grid_path, load_cases_table, rasterize_case, split_rows)

N_FRAMES = 301   # frames 0..300 -> 300 rollout steps


# ----------------------------------------------------------------------------
# Reference data on the FE nodes (from P1's epoch cache)
# ----------------------------------------------------------------------------
def truth_at_nodes(case_dir, frame):
    """(pos, phi, weights) of the reference solution at `frame`, on the nodes of its own mesh.

    Same frame -> epoch mapping as rasterize_case: epoch e = min(frame // 10, last).
    """
    case_dir = Path(case_dir)
    n_epochs = len(list(case_dir.glob("epoch_*.npz")))
    with np.load(case_dir / "epoch_000.npz") as z:
        fpe = z["phi"].shape[0] - 1
    e = min(frame // fpe, n_epochs - 1)
    with np.load(case_dir / f"epoch_{e:03d}.npz") as z:
        pos = z["pos"].astype(np.float64)
        phi = z["phi"][frame - e * fpe].astype(np.float64)
        w = z["weights"].astype(np.float64)
    if w.shape != (len(pos),):
        raise ValueError(f"weights has shape {w.shape} but the mesh has {len(pos)} nodes; "
                         f"node_metrics expects one integration weight per node")
    return pos, phi, w


def seed_centre(case_dir):
    """Weighted centroid of the solid at t=0 (reference for the tip position)."""
    pos, phi, w = truth_at_nodes(case_dir, 0)
    m = phi > 0
    return (w[m, None] * pos[m]).sum(axis=0) / w[m].sum()


def node_metrics(phi_pred, phi_true, w, pos, centre):
    """Metrics for one snapshot, both fields given at the same FE nodes.

    Model-agnostic: the GNN's node predictions can be scored with this same function.
    Tip position = largest distance from `centre` of any node with phi > 0.
    """
    st = phi_true > 0
    sp = phi_pred > 0
    union = w[st | sp].sum()
    iou = w[st & sp].sum() / max(union, 1e-12)
    a_true = w[st].sum()
    a_pred = w[sp].sum()
    r = np.hypot(pos[:, 0] - centre[0], pos[:, 1] - centre[1])
    tip_true = r[st].max() if st.any() else 0.0
    tip_pred = r[sp].max() if sp.any() else 0.0
    return {
        "iou": float(iou),
        "area_true": float(a_true),
        "area_pred": float(a_pred),
        "area_err": float(abs(a_pred - a_true)),
        "area_err_pct": float(100.0 * abs(a_pred - a_true) / max(a_true, 1e-12)),
        "tip_true": float(tip_true),
        "tip_pred": float(tip_pred),
        "tip_err": float(abs(tip_pred - tip_true)),
        "finite": bool(np.isfinite(phi_pred).all()),
    }


def grid_to_nodes(field_grid, pos):
    """Bilinear sampling of a (GRID, GRID) array (indexed [ix, iy]) at node coordinates."""
    scale = (GRID - 1) / DOMAIN
    return map_coordinates(field_grid, [pos[:, 0] * scale, pos[:, 1] * scale],
                           order=1, mode="nearest")


# ----------------------------------------------------------------------------
# CNN rollout
# ----------------------------------------------------------------------------
def initial_state(cache_dir, grid_dir, campaign, case):
    """(2, H, W) grid at t=0: from the grid file if it exists, else rasterized directly."""
    path = grid_path(grid_dir, case, list(range(N_FRAMES)))
    if path.exists():
        return np.array(np.load(path, mmap_mode="r")[0])
    return rasterize_case(find_case_dir(cache_dir, campaign, case), [0])[0]


@torch.no_grad()
def rollout(model, state0, params, snapshots, device):
    """Feed the model's own prediction back for max(snapshots) steps (model = p4.Stepper).

    Returns ({step: (2, H, W) array}, wall-clock seconds for the whole rollout).
    """
    H, W = state0.shape[-2:]
    p = torch.tensor(params, dtype=torch.float32, device=device).view(1, 3, 1, 1).expand(1, 3, H, W)
    s = torch.from_numpy(state0).unsqueeze(0).to(device)
    keep = set(snapshots)
    out = {}
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(1, max(snapshots) + 1):
        s = model.step(s, p)
        if step in keep:
            out[step] = s[0].cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return out, time.perf_counter() - t0


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def summarize(rows, key):
    v = np.array([r[key] for r in rows if r["finite"]], dtype=float)
    if v.size == 0:
        return {"mean": None, "std": None, "median": None}
    return {"mean": float(v.mean()), "std": float(v.std()), "median": float(np.median(v))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(REPO_ROOT / "P1" / "data" / "cases.csv"))
    ap.add_argument("--cache-dir", default=str(REPO_ROOT / "cache"), help="P1 make_cache.py output")
    ap.add_argument("--grid-dir", default=str(HERE / "grid_cache"))
    ap.add_argument("--checkpoint", default=str(HERE / "outputs" / "best_convnext_isotropic.pt"))
    ap.add_argument("--out-dir", default=str(HERE / "outputs" / "eval"))
    ap.add_argument("--splits", nargs="+", default=["test", "outer"], choices=["val", "test", "outer"])
    ap.add_argument("--frames", type=int, nargs="+", default=[100, 200, 300],
                    help="snapshot numbers to score (max 300)")
    ap.add_argument("--max-cases", type=int, default=None, help="first N cases per split (quick checks)")
    ap.add_argument("--fe-seconds", type=float, default=None,
                    help="mean FE-solver wall-clock seconds per case, to report the speed-up")
    args = ap.parse_args()
    if max(args.frames) > N_FRAMES - 1 or min(args.frames) < 1:
        raise SystemExit("--frames must be between 1 and 300")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if ckpt.get("n_frames", N_FRAMES) < max(args.frames) + 1:
        print(f"WARNING: model was trained on frames 0..{ckpt['n_frames'] - 1} but is rolled out to "
              f"t={max(args.frames)}; expect poor long-horizon accuracy.")
    if "delta_rms" not in ckpt:
        raise SystemExit("This checkpoint predates the residual Stepper model - retrain with the current p4.py.")
    model = load_stepper(ckpt, device)

    df = load_cases_table(args.csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"checkpoint": str(args.checkpoint), "device": str(device),
               "checkpoint_val_loss": ckpt.get("val_loss"), "frames": args.frames, "splits": {}}
    rows_all = []

    for split in args.splits:
        rows = split_rows(df, split)[: args.max_cases]
        split_rows_out, times = [], []
        for i, r in enumerate(rows, 1):
            case_dir = find_case_dir(args.cache_dir, r.campaign, r.case)
            preds, secs = rollout(model, initial_state(args.cache_dir, args.grid_dir, r.campaign, r.case),
                                  [r.delta, r.epsilonM, r.D], args.frames, device)
            times.append(secs)
            centre = seed_centre(case_dir)
            for f in args.frames:
                pos, phi_true, w = truth_at_nodes(case_dir, f)
                m = node_metrics(grid_to_nodes(preds[f][0].astype(np.float64), pos), phi_true, w, pos, centre)
                split_rows_out.append({"split": split, "case": r.case, "frame": f, **m})
            last = [x for x in split_rows_out if x["case"] == r.case][-1]
            print(f"[{split} {i}/{len(rows)}] {r.case}: rollout {secs:.1f}s | IoU@t={last['frame']}: "
                  f"{last['iou']:.3f}{'' if last['finite'] else '  (NON-FINITE)'}", flush=True)
        rows_all += split_rows_out

        s = {"n_cases": len(rows), "n_nonfinite_cases": len({x["case"] for x in split_rows_out if not x["finite"]}),
             "rollout_seconds_per_case_mean": float(np.mean(times)) if times else None, "by_frame": {}}
        if args.fe_seconds and times:
            s["speedup_vs_fe"] = args.fe_seconds / float(np.mean(times))
        for f in args.frames:
            fr = [x for x in split_rows_out if x["frame"] == f]
            s["by_frame"][str(f)] = {k: summarize(fr, k) for k in ("iou", "area_err_pct", "tip_err")}
        summary["splits"][split] = s

    with open(out_dir / "eval_per_case.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows_all[0].keys()))
        wr.writeheader()
        wr.writerows(rows_all)
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== Summary (mean over cases; non-finite rollouts excluded) ===")
    for split, s in summary["splits"].items():
        print(f"{split}: {s['n_cases']} cases, {s['n_nonfinite_cases']} non-finite, "
              f"{s['rollout_seconds_per_case_mean']:.1f}s per rollout on {device}"
              + (f", speed-up {s['speedup_vs_fe']:.0f}x vs FE" if "speedup_vs_fe" in s else ""))
        for f, d in s["by_frame"].items():
            print(f"  t={f}: IoU {d['iou']['mean']:.4f} | area err {d['area_err_pct']['mean']:.2f}% "
                  f"| tip err {d['tip_err']['mean']:.2f}")
    print("Wrote", out_dir)


if __name__ == "__main__":
    main()
