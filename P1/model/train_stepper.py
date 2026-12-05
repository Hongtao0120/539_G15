import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.utils.checkpoint

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # P1 folder
from data.amr_data import PARAM_BOX, epoch_of_frame, load_epoch, load_splits, norm_params    # noqa: E402
from model.networks import (N_FRAMES, BundleStepper, GraphAutoencoder, frame_sample, latent_rollout,  # noqa: E402
                            make_stepper, to_device)

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def encode_cases(model, cache_dir, cases, device):
    """Latents [cases, 301, C, L, L] and scaled parameters [cases, 3]."""
    latents, params = [], []
    for case in cases:
        zs, cached = [], None
        for frame in range(N_FRAMES):
            e = epoch_of_frame(frame)
            if cached is None or cached[0] != e:
                cached = (e, load_epoch(cache_dir, case, e))
            s = to_device(frame_sample(cache_dir, case, frame, cached[1], model.enc_grid), device)
            zs.append(model.encode(s)[0].cpu())
        latents.append(torch.stack(zs))
        params.append(norm_params(cached[1]["params"]).astype(np.float32))
        print(f"encoded {case}", flush=True)
    return torch.stack(latents), torch.from_numpy(np.stack(params))


class PlateauLR:
    """Constant learning rate, halved when the validation score (mean of the last `window` checks) has not
    improved for `patience` checks."""

    def __init__(self, opt, patience=3, window=3, factor=0.5, min_lr=0.0):
        self.opt, self.patience, self.window, self.factor, self.min_lr = opt, patience, window, factor, min_lr
        self.scores, self.best, self.bad, self.drops = [], float("inf"), 0, 0

    def step(self):
        pass

    def get_last_lr(self):
        return [g["lr"] for g in self.opt.param_groups]

    def observe(self, score):
        """True when the learning rate was lowered."""
        self.scores.append(score)
        smooth = float(np.mean(self.scores[-self.window:]))
        if smooth < self.best * (1 - 1e-3):
            self.best, self.bad = smooth, 0
            return False
        self.bad += 1
        if self.bad < self.patience:
            return False
        self.bad = 0
        self.drops += 1
        for g in self.opt.param_groups:
            g["lr"] = max(g["lr"] * self.factor, self.min_lr)
        return True

    def state_dict(self):
        return {"scores": self.scores, "best": self.best, "bad": self.bad, "lr": self.get_last_lr()}


@torch.no_grad()
def free_rollout(stepper, z0, p, frames=N_FRAMES):
    """Batched free rollout from z0 [B, C, L, L]: [B, frames, C, L, L]; restores the training mode."""
    was_training = stepper.training
    stepper.eval()
    out, z = [z0[:, None]], z0
    n = 1
    while n < frames:
        if isinstance(stepper, BundleStepper):
            pred = stepper(z[:, None], p)
        else:
            pred = stepper(z, p)[:, None]
        out.append(pred)
        n += pred.shape[1]
        z = pred[:, -1]
    stepper.train(was_training)
    return torch.cat(out, 1)[:, :frames]


def train(stepper, Z, P, args, device, val_fn, handoff=None, case_prob=None, fixed_buf=None):
    """Z: normalized training latents [cases, 301, C, L, L] on the device, P: scaled parameters [cases, 3].
    One call of the stepper predicts K frames (K = 1 for the one-frame stepper); --min-unroll / --max-unroll count
    calls and grow linearly over the first half of training."""
    K = stepper.bundle if isinstance(stepper, BundleStepper) else 1
    opt = torch.optim.AdamW(stepper.parameters(), lr=args.lr, weight_decay=0.0)
    if args.lr_schedule == "plateau":
        sched = PlateauLR(opt, patience=args.plateau_patience, min_lr=args.lr * 0.01)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.01)
    rng = np.random.default_rng(args.seed)
    history, start, best, since_best = [], time.time(), (float("inf"), None), 0
    ema = None
    if args.ema > 0:
        ema = copy.deepcopy(stepper).eval()
        for q in ema.parameters():
            q.requires_grad_(False)
    val_model = ema if ema is not None else stepper
    n_self = int(round(args.self_frac * args.batch))
    n_hand = int(round(args.handoff_frac * args.batch)) if handoff is not None else 0
    assert n_self + n_hand <= args.batch, "self-rollout and handoff starts exceed the batch"
    assert K > 1 or n_self + n_hand == 0, "self-rollout and handoff starts are for the 10-frame stepper"
    buf, train_err = None, None

    def refresh():
        nonlocal buf, train_err
        if fixed_buf is not None:                       # specialist: the frozen 10-frame stepper's own states
            buf = fixed_buf
            return
        buf = torch.empty_like(Z) if buf is None else buf
        for i in range(0, len(Z), 16):
            buf[i:i + 16] = free_rollout(stepper, Z[i:i + 16, 0], P[i:i + 16], Z.shape[1])
        train_err = (buf - Z).square().mean(dim=(2, 3, 4)).mean(1).sqrt()

    def validate(row):
        errs = np.asarray(val_fn(val_model))
        row["val_phase_error_worst"] = float(errs.max())
        row["val_phase_error_mean"] = float(errs.mean())
        row["val_score"] = float(errs.max()) if args.select == "worst" else 0.5 * float(errs.mean() + errs.max())
        if train_err is not None:
            row["train_rollout_rmse_mean"] = float(train_err.mean())
        return row["val_score"]

    def save_best(score):
        nonlocal best
        best = (score, {k: v.detach().clone() for k, v in val_model.state_dict().items()})
        torch.save(best[1], os.path.join(args.out, "stepper_best.pt"))

    if n_self > 0 and args.self_after == 0:
        refresh()
    if args.init:
        row = {"step": 0, "seconds": 0.0}                # score of the starting stepper, the reference
        save_best(validate(row))
        stepper.train()
        history.append(row)
        print(json.dumps(row), flush=True)
    for step in range(1, args.steps + 1):
        calls = int(min(args.max_unroll, args.min_unroll + (args.max_unroll - args.min_unroll) * step / (0.5 * args.steps)))
        n0 = N_FRAMES - calls * K
        if args.t0_max:
            n0 = min(n0, args.t0_max + 1)
        if case_prob is not None:
            ci = torch.from_numpy(rng.choice(len(Z), size=args.batch, p=case_prob)).to(device)
        else:
            ci = torch.from_numpy(rng.integers(len(Z), size=args.batch)).to(device)
        if args.late_weight > 0 or args.specialist_from:
            prob = 1.0 + args.late_weight * np.arange(n0) / (N_FRAMES - 1)
            prob[:args.specialist_from] = 0.0
            t0 = torch.from_numpy(rng.choice(n0, size=args.batch, p=prob / prob.sum())).to(device)
        else:
            t0 = torch.from_numpy(rng.integers(n0, size=args.batch)).to(device)
        z = Z[ci, t0]
        use_self = n_self > 0 and step > args.self_after
        if use_self:
            if buf is None:
                refresh()
            z[:n_self] = buf[ci[:n_self], t0[:n_self]]            # starts from the stepper's own (drifted) state
        if n_hand > 0:
            sl = slice(n_self, n_self + n_hand)                    # starts from the one-frame stepper's state
            t0[sl] = torch.from_numpy(rng.integers(args.handoff_min, args.handoff_max + 1, size=n_hand)).to(device)
            z[sl] = handoff[ci[sl], t0[sl]]
        z = z + args.noise * torch.randn_like(z)
        p = P[ci]
        loss, weight_sum = 0.0, 0.0
        for j in range(calls):
            inp = z[:, None] if K > 1 else z
            if args.grad_checkpoint:     # recompute each call's activations in the backward pass (saves memory)
                pred = torch.utils.checkpoint.checkpoint(stepper, inp, p, use_reentrant=False)
            else:
                pred = stepper(inp, p)
            pred = pred if K > 1 else pred[:, None]                                  # [B, K, C, L, L]
            t = t0[:, None] + j * K + torch.arange(1, K + 1, device=device)[None]    # frame numbers [B, K]
            w = 1.0 + args.late_weight * t.float() / (N_FRAMES - 1)
            per = (pred - Z[ci[:, None], t]).square().mean(dim=(2, 3, 4))
            loss = loss + (w * per).sum()
            weight_sum = weight_sum + w.sum()
            z = pred[:, -1]
        loss = loss / weight_sum
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(stepper.parameters(), 1.0)
        opt.step()
        sched.step()
        if ema is not None:
            with torch.no_grad():
                for qe, qs in zip(ema.parameters(), stepper.parameters()):
                    qe.lerp_(qs, 1.0 - args.ema)
        if use_self and step % args.refresh_every == 0:
            refresh()
        if step % 1000 == 0 or step % args.eval_every == 0:
            row = {"step": step, "loss": loss.item(), "calls": calls, "lr": sched.get_last_lr()[0],
                   "seconds": time.time() - start, "peak_memory_GB": torch.cuda.max_memory_allocated() / 2 ** 30}
            if step % args.eval_every == 0:
                score = validate(row)
                if isinstance(sched, PlateauLR) and sched.observe(score):
                    if args.max_lr_drops and sched.drops > args.max_lr_drops:
                        row["stopped"] = "validation stopped improving at the lowest learning rate"
                    else:
                        row["lr_lowered_to"] = sched.get_last_lr()[0]
                if score < best[0]:
                    save_best(score)
                    since_best = 0
                else:
                    since_best += 1
                    if args.early_stop and since_best >= args.early_stop:
                        row["stopped"] = f"early stop: no better checkpoint in {since_best} evaluations"
                torch.save({"step": step, "stepper": stepper.state_dict(),
                            "ema": ema.state_dict() if ema is not None else None, "optimizer": opt.state_dict(),
                            "scheduler": sched.state_dict(), "best_score": best[0]},
                           os.path.join(args.out, "stepper_last.pt"))
                stepper.train()
            history.append(row)
            print(json.dumps(row), flush=True)
            if row.get("stopped"):
                break
    if best[1] is not None:
        stepper.load_state_dict(best[1])
    elif ema is not None:
        stepper.load_state_dict(ema.state_dict())
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.path.join(HERE, "weights"),
                    help="autoencoder.pt, config.json and latent_normalization.pt of the frozen autoencoder")
    ap.add_argument("--cache-dir", default="../cache")
    ap.add_argument("--split", default=os.path.join(HERE, "..", "data", "splits_c2_general.json"))
    ap.add_argument("--latents", default=None, help="encoded latents (default <out>/latents.pt; encoded if missing)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bundle", type=int, default=1, help="frames per call: 1 = one-frame stepper, 10 = 10-frame")
    ap.add_argument("--init", default=None, help="stepper state dict to start from (fine-tuning, specialist)")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-schedule", choices=["cosine", "plateau"], default="cosine")
    ap.add_argument("--plateau-patience", type=int, default=3)
    ap.add_argument("--max-lr-drops", type=int, default=0, help="plateau: stop after this many halvings (0 = never)")
    ap.add_argument("--early-stop", type=int, default=0, help="stop after this many evaluations without a better one")
    ap.add_argument("--min-unroll", type=int, default=1, help="calls per sample at the start of training")
    ap.add_argument("--max-unroll", type=int, default=16, help="calls per sample from the middle of training on")
    ap.add_argument("--t0-max", type=int, default=0, help="latest start frame (0 = any)")
    ap.add_argument("--noise", type=float, default=0.01, help="Gaussian noise on the start state")
    ap.add_argument("--late-weight", type=float, default=0.0, help="frame t weighted by 1 + late_weight * t / 300")
    ap.add_argument("--self-frac", type=float, default=0.0, help="part of each batch starting from own rollouts")
    ap.add_argument("--self-after", type=int, default=0, help="first step with own-rollout starts")
    ap.add_argument("--refresh-every", type=int, default=500, help="steps between own-rollout refreshes")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the weights (0 = off)")
    ap.add_argument("--handoff-stepper", default=None, help="one-frame stepper (state dict) for handoff starts")
    ap.add_argument("--handoff-frac", type=float, default=0.5)
    ap.add_argument("--handoff-min", type=int, default=20)
    ap.add_argument("--handoff-max", type=int, default=50)
    ap.add_argument("--handoff-val", type=int, default=30, help="handoff frame of the validation rollouts")
    ap.add_argument("--specialist-from", type=int, default=0, help="train a specialist for frames >= this (0 = off)")
    ap.add_argument("--delta-min", type=float, default=0.85, help="specialist: cases with delta >= this")
    ap.add_argument("--select", choices=["worst", "mean_worst"], default="worst")
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--val-frames", default="100,200,300", help="frames of the decoded phase error")
    ap.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    split = load_splits(args.split)

    with open(os.path.join(args.model_dir, "config.json")) as fh:
        config = json.load(fh)
    ae = GraphAutoencoder(**config["autoencoder"]).to(device).eval()
    ae.load_state_dict(torch.load(os.path.join(args.model_dir, "autoencoder.pt"), map_location=device,
                                  weights_only=True))
    for q in ae.parameters():
        q.requires_grad_(False)
    norm = torch.load(os.path.join(args.model_dir, "latent_normalization.pt"), map_location="cpu", weights_only=True)
    mean, std = norm["mean"][0], norm["std"][0]                                     # [C, 1, 1]

    t_enc = time.time()
    latent_path = args.latents or os.path.join(args.out, "latents.pt")
    data = torch.load(latent_path, weights_only=True) if os.path.exists(latent_path) else None
    if data is None or data["train"] != split["train"] or data["val"] != split["val"]:
        Ztr, Ptr = encode_cases(ae, args.cache_dir, split["train"], device)
        Zva, Pva = encode_cases(ae, args.cache_dir, split["val"], device)
        data = {"Ztr": Ztr, "Ptr": Ptr, "Zva": Zva, "Pva": Pva, "train": split["train"], "val": split["val"]}
        torch.save(data, latent_path)
    encode_seconds = time.time() - t_enc
    Ztr = ((data["Ztr"] - mean) / std).to(device)
    Zva = ((data["Zva"] - mean) / std).to(device)
    Ptr, Pva = data["Ptr"].to(device), data["Pva"].to(device)

    channels = config["autoencoder"].get("latent_channels", 4)
    stepper = make_stepper(channels, args.hidden, args.blocks, bundle=args.bundle).to(device)
    if args.init:
        stepper.load_state_dict(torch.load(args.init, map_location=device, weights_only=True))
        print(f"stepper initialized from {args.init}", flush=True)

    hand = None
    if args.handoff_stepper:
        hand = make_stepper(channels, 128, 8).to(device).eval()
        hand.load_state_dict(torch.load(args.handoff_stepper, map_location=device, weights_only=True))
        for q in hand.parameters():
            q.requires_grad_(False)

    lo, hi = PARAM_BOX[0]
    spec_scaled = 2 * (args.delta_min - lo) / (hi - lo) - 1
    general, case_prob = None, None
    if args.specialist_from:
        assert args.bundle > 1 and hand is not None and args.init, "a specialist needs --bundle, --init and a handoff stepper"
        general = copy.deepcopy(stepper).eval()                    # frozen 10-frame stepper
        for q in general.parameters():
            q.requires_grad_(False)
        sel = (Ptr[:, 0] >= spec_scaled - 1e-6).cpu().numpy()
        case_prob = np.where(sel, 1.0 / sel.sum(), 0.0)
        args.handoff_frac = 0.0
        print(f"specialist: frames >= {args.specialist_from}, delta >= {args.delta_min}: {int(sel.sum())} of "
              f"{len(sel)} training cases", flush=True)

    @torch.no_grad()
    def rollout(model, z0, p, last):
        """Free rollout [last + 1, C, L, L] as in the final model: frames 0 .. handoff_val from the one-frame
        stepper (if given), then the 10-frame stepper; for a specialist, the frozen 10-frame stepper up to
        --specialist-from and the trained model after it."""
        if hand is None:
            return free_rollout(model, z0, p, last + 1)[0]
        head = latent_rollout(hand, z0, p, args.handoff_val)
        if general is not None:
            mid = free_rollout(general, head[-1:], p, args.specialist_from - args.handoff_val + 1)[0]
            tail = free_rollout(model, mid[-1:], p, last + 1 - args.specialist_from)[0]
            return torch.cat([head[:-1], mid[:-1], tail])
        tail = free_rollout(model, head[-1:], p, last + 1 - args.handoff_val)[0]
        return torch.cat([head[:-1], tail])

    handoff = None
    if hand is not None and general is None:
        with torch.no_grad():                                   # one-frame stepper states [cases, max + 1, C, L, L]
            handoff = torch.cat([free_rollout(hand, Ztr[i:i + 16, 0], Ptr[i:i + 16], args.handoff_max + 1)
                                 for i in range(0, len(Ztr), 16)])
        print(f"handoff starts: frames {args.handoff_min}-{args.handoff_max} of {args.handoff_stepper}, "
              f"validation handoff at frame {args.handoff_val}", flush=True)

    val_idx = list(range(len(Zva)))
    fixed_buf = None
    if general is not None:
        val_idx = [i for i in val_idx if float(Pva[i, 0]) >= spec_scaled - 1e-6]
        fixed_buf = torch.zeros_like(Ztr)
        for i in np.where(case_prob > 0)[0]:
            fixed_buf[i] = rollout(general, Ztr[i, :1], Ptr[i:i + 1], N_FRAMES - 1)
    print("validation cases:", [split["val"][i] for i in val_idx], flush=True)

    frames = tuple(int(f) for f in args.val_frames.split(","))
    val_samples = {(i, f): frame_sample(args.cache_dir, split["val"][i], f, enc_grid=ae.enc_grid)
                   for i in val_idx for f in frames}
    mean_d, std_d = mean.to(device), std.to(device)
    print(f"checkpoint selection on the decoded phase error at t = {frames}", flush=True)

    @torch.no_grad()
    def phase_error(z, sample):
        s = to_device(sample, device)
        phi, _ = ae.decode((z * std_d + mean_d)[None], s)
        sp, st, w = (1 + phi) / 2, (1 + s["phi"]) / 2, s["weights"]
        return 100 * float(torch.sqrt((w * (sp - st) ** 2).sum() / (w * st ** 2).sum()))

    def val_fn(model):
        errs = []
        for i in val_idx:
            zs = rollout(model, Zva[i, :1], Pva[i:i + 1], max(frames))
            errs.append(float(np.mean([phase_error(zs[f], val_samples[(i, f)]) for f in frames])))
        return errs

    history = train(stepper, Ztr, Ptr, args, device, val_fn, handoff=handoff, case_prob=case_prob,
                    fixed_buf=fixed_buf)
    torch.save(stepper.state_dict(), os.path.join(args.out, "stepper.pt"))
    with open(os.path.join(args.out, "report.json"), "w") as fh:
        json.dump({"args": vars(args), "train_cases": len(split["train"]), "encode_seconds": encode_seconds,
                   "history": history}, fh, indent=1)
    best = min((r["val_score"] for r in history if "val_score" in r), default=float("nan"))
    print(f"best validation score (phase error, %): {best:.3f}", flush=True)


if __name__ == "__main__":
    main()
