import json
import math
import os
import time

import numpy as np
import torch

from model.networks import (GraphAutoencoder, SwitchedStepper, frame_sample, latent_rollout, make_stepper,
                            mesh_sample, to_device)
from remesh.remesh_transfer import MESH_KEYS, next_mesh, transfer_matrix
from data.amr_data import (FINEST, FRAMES_PER_EPOCH, N_EPOCHS, PARAM_BOX, interface_points, load_epoch, norm_params,
                           state_frames)

CENTRE = 250.0
THETA0 = 0.125                                        # crystal orientation (rad)
ARM_ANGLES = THETA0 + np.arange(4) * math.pi / 2
AREA = 500.0 * 500.0


def seed_centre(d0):
    """Weighted centroid of the solid at t = 0 (the seed): reference point of the tip position."""
    pos, w, solid = d0["pos"].astype(np.float64), d0["weights"].astype(np.float64), d0["phi"][0] > 0
    return (w[solid, None] * pos[solid]).sum(0) / w[solid].sum()


def frame_errors(pos, w, phi_p, phi_t, centre):
    """Errors of one predicted frame against the solver, both on the same mesh nodes (w: integration weights).
      solid_iou                 overlap of the solid regions (phi > 0): area of intersection / area of union
      solid_area_error_percent  |A_pred - A_true| / A_true of the solid area
      tip_error_cells           difference of the tip distances (farthest solid node from the seed centre),
                                in finest cells (2.604 solver units)
      phi_rel_l2_percent        phase relative error ||s_pred - s_true|| / ||s_true||, s = (1 + phi) / 2;
                                used to select the checkpoints during training
    The first three are defined as in P4/p4_eval.py (node_metrics). phi_rmse_percent is kept only because
    final/run_eval.py and the C4 calibration (P3) read it."""
    sp, st = phi_p > 0, phi_t > 0
    union = w[sp | st].sum()
    a_p, a_t = w[sp].sum(), w[st].sum()
    r = np.hypot(pos[:, 0] - centre[0], pos[:, 1] - centre[1])
    tip_p = r[sp].max() if sp.any() else 0.0
    tip_t = r[st].max() if st.any() else 0.0
    s_p, s_t = (1 + phi_p) / 2, (1 + phi_t) / 2
    return {"solid_iou": float(w[sp & st].sum() / union) if union > 0 else 1.0,
            "solid_area_error_percent": 100 * float(abs(a_p - a_t) / max(a_t, 1e-12)),
            "tip_error_cells": float(abs(tip_p - tip_t) / FINEST),
            "phi_rel_l2_percent": 100 * float(np.sqrt((w * (s_p - s_t) ** 2).sum() / (w * s_t ** 2).sum())),
            "phi_rmse_percent": 100 * float(np.sqrt((w * (phi_p - phi_t) ** 2).sum() / w.sum()))}


def arm_tips(pos, edge_index, phi):
    """Tip of each of the 4 arms: the phi = 0 point farthest along the arm direction
    within +-45 degrees of it. Returns [4, 2]; NaN rows for arms without interface points."""
    points = interface_points(np.asarray(pos, dtype=np.float64), edge_index, phi)
    tips = np.full((4, 2), np.nan)
    if len(points) == 0:
        return tips
    v = points - CENTRE
    angles = np.arctan2(v[:, 1], v[:, 0])
    for k, angle in enumerate(ARM_ANGLES):
        sector = np.abs(np.angle(np.exp(1j * (angles - angle)))) <= math.pi / 4
        if sector.any():
            direction = np.array([math.cos(angle), math.sin(angle)])
            tips[k] = points[sector][np.argmax(v[sector] @ direction)]
    return tips


def field_stats(mesh, phi):
    """Summary statistics of one frame for the trust check: solid fraction and mean tip radius."""
    w = mesh["weights"].astype(np.float64)
    tips = arm_tips(mesh["pos"], mesh["edge_index"], phi)
    radii = np.hypot(tips[:, 0] - CENTRE, tips[:, 1] - CENTRE)
    return {"solid_fraction": float((w * (1 + phi) / 2).sum() / AREA),
            "tip_radius_mean": float(np.nanmean(radii)) if np.isfinite(radii).any() else float("nan")}


def load_model(model_dir, device):
    """Trained model: autoencoder, stepper and latent normalization from model_dir.
    config.json (optional) holds {"autoencoder": {GraphAutoencoder arguments},
    "stepper": {make_stepper arguments}}; without it the default design is used.
    With a "switch" entry the returned stepper is the SwitchedStepper of the final model:
      stepper.pt            one-frame stepper ("stepper" arguments), frames 0 .. one_frame_until
      stepper_10frame.pt    10-frame stepper ("ten_frame" arguments), up to t = 300
      specialist.pt         10-frame specialist (same arguments), from specialist_from for delta >= specialist_delta_min
    latent_rollout(stepper, z0, p) and run_case work the same way for both kinds of stepper."""
    config = {"autoencoder": {}, "stepper": {"channels": 4}}
    if os.path.exists(f"{model_dir}/config.json"):
        with open(f"{model_dir}/config.json") as fh:
            config.update(json.load(fh))
    ae = GraphAutoencoder(**config["autoencoder"]).to(device).eval()
    ae.load_state_dict(torch.load(f"{model_dir}/autoencoder.pt", map_location=device, weights_only=True))

    def stepper_from(file, arguments):
        m = make_stepper(**arguments).to(device).eval()
        m.load_state_dict(torch.load(f"{model_dir}/{file}", map_location=device, weights_only=True))
        return m

    stepper = stepper_from("stepper.pt", config["stepper"])
    if "switch" in config:
        sw = config["switch"]
        ten = stepper_from("stepper_10frame.pt", config["ten_frame"])
        spec = stepper_from("specialist.pt", config["ten_frame"]) if sw.get("specialist_delta_min") is not None \
            else None
        lo, hi = PARAM_BOX[0]
        spec_scaled = None if spec is None else 2 * (sw["specialist_delta_min"] - lo) / (hi - lo) - 1
        stepper = SwitchedStepper(stepper, ten, spec, sw["one_frame_until"], sw.get("specialist_from", 100),
                                  spec_scaled).eval()
    norm = torch.load(f"{model_dir}/latent_normalization.pt", map_location=device, weights_only=True)
    return ae, stepper, norm["mean"].to(device), norm["std"].to(device)


@torch.no_grad()
def run_case(ae, stepper, mean, std, cache_dir, case, device):
    """Autonomous rollout on the meshes built by remeshing; one row per decoded frame (10, 20, ..., 300) and timings."""
    timing = {"latent": 0.0, "decode": 0.0, "remesh": 0.0}
    t0 = time.perf_counter()
    d0 = load_epoch(cache_dir, case, 0)
    p = torch.from_numpy(norm_params(d0["params"]).astype(np.float32))[None].to(device)
    z0 = (ae.encode(to_device(frame_sample(cache_dir, case, 0, d0, ae.enc_grid), device)) - mean) / std
    zs = latent_rollout(stepper, z0, p) * std + mean
    if device.type == "cuda":
        torch.cuda.synchronize()
    timing["latent"] = time.perf_counter() - t0
    rows, mesh = [], {k: d0[k] for k in MESH_KEYS}
    centre = seed_centre(d0)
    for e in range(N_EPOCHS):
        d = load_epoch(cache_dir, case, e)
        frame = FRAMES_PER_EPOCH * (e + 1)
        t1 = time.perf_counter()
        phi, _ = ae.decode(zs[frame][None], to_device(mesh_sample(mesh, enc_grid=ae.enc_grid), device))
        phi = phi.double().cpu().numpy()
        timing["decode"] += time.perf_counter() - t1
        # The solver's frame 10e + 10 (stored as index 10 of epoch e), moved onto the pipeline mesh.
        truth = transfer_matrix(d, mesh["pos"]) @ state_frames(d)[FRAMES_PER_EPOCH].astype(np.float64)
        rows.append({"case": case, "frame": frame, "nodes": len(phi),
                     **frame_errors(np.asarray(mesh["pos"], dtype=np.float64), mesh["weights"].astype(np.float64),
                                    phi, truth[:, 0], centre),
                     "stats_pred": field_stats(mesh, phi), "stats_true": field_stats(mesh, truth[:, 0])})
        if e < N_EPOCHS - 1:
            t2 = time.perf_counter()
            mesh = next_mesh(mesh, phi)
            timing["remesh"] += time.perf_counter() - t2
    timing["total"] = time.perf_counter() - t0
    return rows, timing
