"""P4: CNN baseline (SI-ConvNeXt from LLNL NPS) trained on 256x256 grids of the AMR data.

Run from anywhere:
    python P4/p4.py --epochs 10

Data: split comes from P1/data/cases.csv; fields come from P1's cache (make_cache.py),
rasterized once to P4/grid_cache. See P4/README.md.

Model: the ConvNeXt backbone does not predict the next state directly. It predicts the
CHANGE over one step, in units of the typical one-step change (`delta_rms`):
    next = clamp_phi( state + backbone(state, params) * delta_rms )
This removes the identity mapping from what the network has to learn, and phi is kept in its
physical range [-1, 1] so a rollout cannot run away. Training adds input noise and optionally
unrolls several steps on the model's own predictions (--unroll) to reduce error compounding.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from p4_data import FrameDataset, load_cases_table

NPS_URL = "https://github.com/llnl/NPS.git"


# Model
def build_model():
    """SI-ConvNeXt backbone (isotropic ConvNeXt from NPS). Input: [phi, u, delta, eps_M, D]."""
    clone = HERE / "NPS"
    if not clone.exists():
        subprocess.run(["git", "clone", NPS_URL, str(clone)], check=True)
    # The repo's package is NPS/NPS/model, so the clone folder itself must be on sys.path
    # for `NPS.model` to resolve to the inner package.
    if (clone / "NPS" / "model").is_dir():
        root = clone
    # layout where the clone is the package
    elif (clone / "model").is_dir():
        root = HERE
    else:
        raise RuntimeError(f"Could not find the NPS 'model' package under {clone}")
    sys.path.insert(0, str(root))
    from NPS.model.convnext import ConvNeXtIsotropic
    return ConvNeXtIsotropic(in_chans=5, num_classes=2, depth=4, dim=64, DIM=2)


class Stepper(nn.Module):
    """One time step: next = clamp_phi(state + backbone(state, normalized params) * delta_rms).

    state    : (B, 2, H, W) raw [phi, u]
    params   : (B, 3, 1, 1) raw [delta, epsilon_M, D]; scaled to [-1, 1] with the TRAINING
               cases' min/max (lo, hi) before going into the backbone
    delta_rms: (2,) RMS one-step change of [phi, u] over the training cases
    """

    def __init__(self, backbone, lo, hi, delta_rms, clamp_phi=True):
        super().__init__()
        self.backbone = backbone
        self.clamp_phi = clamp_phi
        self.register_buffer("lo", torch.tensor(lo, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("hi", torch.tensor(hi, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("rms", torch.tensor(delta_rms, dtype=torch.float32).view(1, 2, 1, 1))

    def step(self, state, params):
        H, W = state.shape[-2:]
        pn = 2.0 * (params - self.lo) / (self.hi - self.lo) - 1.0
        change = self.backbone(torch.cat([state, pn.expand(-1, -1, H, W)], dim=1))
        nxt = state + change * self.rms
        if self.clamp_phi:
            nxt = torch.cat([nxt[:, :1].clamp(-1.0, 1.0), nxt[:, 1:]], dim=1)
        return nxt


def load_stepper(ckpt, device):
    """Rebuild a Stepper from a checkpoint written by train_model()."""
    model = Stepper(build_model(), ckpt["param_lo"], ckpt["param_hi"], ckpt["delta_rms"],
                    ckpt.get("clamp_phi", True)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def estimate_delta_rms(ds, n_cases=10, seed=0):
    """RMS one-step change of [phi, u] over a sample of the dataset's (training) cases."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds.paths), size=min(n_cases, len(ds.paths)), replace=False)
    ss = np.zeros(2)
    n = 0
    for c in idx:
        arr = np.load(ds.paths[c], mmap_mode="r")
        for s in range(0, arr.shape[0] - 1, 50):
            a = np.asarray(arr[s:s + 51], dtype=np.float64)
            if a.shape[0] < 2:
                break
            d = np.diff(a, axis=0)
            ss += (d ** 2).sum(axis=(0, 2, 3))
            n += d.shape[0] * d.shape[2] * d.shape[3]
    return np.maximum(np.sqrt(ss / n), 1e-6).tolist()


# Training / validation
# Loss = mean over the unrolled steps of MSE((prediction - truth) / delta_rms). For ONE step,
# a value of 1.0 is what you get by predicting "no change"; below 1.0 beats that baseline.
def train_epoch(model, loader, optimizer, device, noise_level):
    model.train()
    total = 0.0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        state = x[:, :2]
        params = x[:, 2:5, :1, :1]
        if noise_level > 0: # noise on phi and u only
            state = state + torch.randn_like(state) * noise_level
        K = y.size(1)
        optimizer.zero_grad()
        batch_loss = 0.0
        for k in range(K):
            nxt = model.step(state, params)
            loss = (((nxt - y[:, k]) / model.rms) ** 2).mean() / K
            loss.backward()
            batch_loss += loss.item()
            # next step starts from the model's own output
            state = nxt.detach()
        optimizer.step()
        total += batch_loss * x.size(0)
    return total / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total = 0.0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        state = x[:, :2]
        params = x[:, 2:5, :1, :1]
        K = y.size(1)
        batch_loss = 0.0
        for k in range(K):
            state = model.step(state, params)
            batch_loss += (((state - y[:, k]) / model.rms) ** 2).mean().item() / K
        total += batch_loss * x.size(0)
    return total / len(loader.dataset)


def case_subset_loader(dataset, n_cases, batch_size, shuffle, num_workers=0):
    """Loader over ALL windows of n_cases randomly chosen cases (fresh draw per call)."""
    n_total = len(dataset.case_ids)
    chosen = np.random.choice(n_total, size=min(n_cases, n_total), replace=False)
    return DataLoader(Subset(dataset, dataset.pair_indices(chosen)), batch_size=batch_size,
                      shuffle=shuffle, num_workers=num_workers)


def train_model(model, train_ds, val_ds, optimizer, device, out_dir, ckpt_extra,
                epochs, batch_size, noise_level, max_train_cases, max_val_cases, num_workers):
    out_dir.mkdir(parents=True, exist_ok=True)
    full_train = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    full_val = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    best = float("inf")
    history = {"train_loss": [], "val_loss": []}
    print(f"Training on {device}: {len(train_ds.case_ids)} train cases / {len(val_ds.case_ids)} val cases "
          f"({train_ds.n_pairs} windows per case, unroll {train_ds.unroll})")
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        epoch_time = time.time()
        tl = (case_subset_loader(train_ds, max_train_cases, batch_size, True, num_workers)
              if max_train_cases else full_train)
        vl = (case_subset_loader(val_ds, max_val_cases, batch_size, False, num_workers)
              if max_val_cases else full_val)
        train_loss = train_epoch(model, tl, optimizer, device, noise_level)
        val_loss = validate(model, vl, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"Epoch {epoch:02d}/{epochs:02d} | train {train_loss:.6f} | val {val_loss:.6f} "
              f"| {time.time() - epoch_time:.1f}s")
        if val_loss < best:
            best = val_loss
            torch.save({"model_state": model.state_dict(), **ckpt_extra, "val_loss": best},
                       out_dir / "best_convnext_isotropic.pt")
            print(f"  --> saved new best (val {best:.6f})")
    print(f"Done in {(time.time() - start_time) / 60:.1f} min | best val {best:.6f}")

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, epochs + 1), history["train_loss"], marker="o", label="Train")
    plt.plot(range(1, epochs + 1), history["val_loss"], marker="s", label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Normalized MSE (1.0 = predict no change, for 1 step)")
    plt.grid(True)
    plt.legend()
    plt.title("ConvNeXtIsotropic training and validation loss")
    plt.savefig(out_dir / "training_plot.png", dpi=300, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(REPO_ROOT / "P1" / "data" / "cases.csv"))
    ap.add_argument("--cache-dir", default=str(REPO_ROOT / "cache"), help="P1 make_cache.py output")
    ap.add_argument("--grid-dir", default=str(HERE / "grid_cache"))
    ap.add_argument("--out-dir", default=str(HERE / "outputs"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--unroll", type=int, default=2,
                    help="steps rolled out on the model's own predictions per training sample "
                         "(1 = ordinary one-step training; cost grows linearly)")
    ap.add_argument("--no-clamp", action="store_true", help="do not clamp phi to [-1, 1]")
    ap.add_argument("--n-frames", type=int, default=301,
                    help="frames 0..n-1 per case (301 = every frame; fewer for quick tests)")
    ap.add_argument("--max-train-cases", type=int, default=None,
                    help="each epoch, train on ALL windows of this many randomly chosen "
                         "train cases (fresh draw every epoch); default: all train cases")
    ap.add_argument("--max-val-cases", type=int, default=None,
                    help="same for validation; default: all val cases")
    ap.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes")
    ap.add_argument("--prepare-only", action="store_true",
                    help="rasterize the grid files for ALL splits (train/val/test/outer), then exit")
    ap.add_argument("--seed", type=int, default=539)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    frames = range(args.n_frames)
    if args.prepare_only:
        for split in ("train", "val", "test", "outer"):
            FrameDataset(args.cache_dir, args.grid_dir, args.csv, split, frames)
        print("Grid files ready in", args.grid_dir)
        return
    train_ds = FrameDataset(args.cache_dir, args.grid_dir, args.csv, "train", frames, args.unroll)
    val_ds = FrameDataset(args.cache_dir, args.grid_dir, args.csv, "val", frames, args.unroll)

    df = load_cases_table(args.csv)
    tr = df[df["set"] == "train"][["delta", "epsilonM", "D"]]
    lo = tr.min().tolist()
    hi = tr.max().tolist()
    delta_rms = estimate_delta_rms(train_ds)
    print(f"RMS one-step change (phi, u): {delta_rms}")

    model = Stepper(build_model(), lo, hi, delta_rms, clamp_phi=not args.no_clamp).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    extra = {"param_lo": lo, "param_hi": hi, "delta_rms": delta_rms, "clamp_phi": not args.no_clamp,
             "n_frames": args.n_frames, "unroll": args.unroll}
    train_model(model, train_ds, val_ds, optimizer, device, Path(args.out_dir), extra,
                args.epochs, args.batch_size, args.noise,
                args.max_train_cases, args.max_val_cases, args.num_workers)


if __name__ == "__main__":
    main()
