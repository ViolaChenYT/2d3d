"""
train.py  -  Alternating rigid-plane fitting with a persistent residual field.

Given a 3D source volume and a 2D reference image:
  1. keep a single network whose output always means residual coordinates
     relative to the fixed initialization plane R_init
  2. periodically fit a rigid plane G(h, w) = p + u(h) e1 + v(w) e2 to the
     current absolute sampling coordinates R(h, w)
  3. use that fitted plane only for the local-deformation penalty and the
     reference normal in the Jacobian barrier

The optimized surface is

    R(h, w) = R_init(h, w) + Delta(h, w)

with Delta predicted by the persistent coordinate MLP.
"""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import math
from fractions import Fraction
import os
import sys

if "MPLCONFIGDIR" not in os.environ:
    _mpl_config_dir = os.path.join("/tmp", f"matplotlib-{os.getuid()}")
    os.makedirs(_mpl_config_dir, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = _mpl_config_dir

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from estimate_initial_pose import (
    DEFAULT_INIT_X, DEFAULT_INIT_Y, DEFAULT_INIT_Z, add_prefilter_arguments, search_options_from_args, fft_options,
    orientation_matches, Pose, plane_coords, initial_pose_path, load_initial_pose, optional_init_xyz, reference_hw, write_initial_pose,
)
from MIND import mind_loss_2d_multichannel
from network import DisplacementField3D
from utils import (
    SpatialTransformerCoords3D,
    build_initial_coords_tensor,
    fit_rigid_plane_to_coords,
    generate_grid2D_tensor,
    magnitude_loss, bending_map,
    neg_Jdet_loss,
    plane_params_to_string,
)
def resolve_device(name: str) -> torch.device:
    """'auto' picks cuda > mps > cpu; any other string is used as given (e.g. cpu, cuda:1, mps)."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

BASE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE, "figure")
DATA_DIR = os.path.join(BASE, "data")

DEFAULT_ALT_ITERS = 6
DEFAULT_EPOCHS_PER_ALT = 500
DEFAULT_LR = 0.005
DEFAULT_LR_DECAY = 1.0
DEFAULT_SIGMA_START = 1.0
DEFAULT_LAMBDA_B = 0.0
DEFAULT_LAMBDA_J = 2.5
DEFAULT_LAMBDA_V = 0.0005
DEFAULT_JAC_EPS = 0.5
DEFAULT_DEVICE = "auto"
DEFAULT_INIT_GUESS = True  # Normal-based silhouette search followed by two local FFT rounds.
DEFAULT_LOG_EVERY = 100
DEFAULT_SCREEN_FRACTION = 0.2
DEFAULT_CHECK_EVERY = 10
DEFAULT_PATIENCE = 5
DEFAULT_MIN_DELTA = 1e-4
DEFAULT_EDGE_WEIGHT = 0.0
DEFAULT_EDGE_STRIDE = 8


def parse_args():
    p = argparse.ArgumentParser(description="Alternating rigid-plane 3D-to-2D alignment")
    p.add_argument("--volume_path", required=True, help="Path to (H,W,D) .npy volume")
    p.add_argument("--reference_path", required=True, help="Path to (H,W) or channel-first (C,H,W) .npy reference")
    p.add_argument("--init_x", type=float,
                   help="Initial top-left coordinate along the first volume axis")
    p.add_argument("--init_y", type=float,
                   help="Initial top-left coordinate along the second volume axis")
    p.add_argument("--init_z", type=float,
                   help="Initial plane depth coordinate")
    p.add_argument("--init_guess", nargs="?", const="true", default=str(DEFAULT_INIT_GUESS).lower(),
                   type=str.lower, choices=("true", "false"),
                   help="Load or estimate the pose by default. Use false to start from --init_x/y/z directly")
    p.add_argument("--alt_iters", default=DEFAULT_ALT_ITERS, type=int,
                   help="Number of alternating rigid-fit / residual-training blocks")
    p.add_argument("--epochs_per_alt", default=DEFAULT_EPOCHS_PER_ALT, type=int,
                   help="Optimization iterations in each residual-training block")
    p.add_argument("--lr", default=DEFAULT_LR, type=float)
    p.add_argument("--lr_decay", default=DEFAULT_LR_DECAY, type=float,
                   help="Per-alternation multiplicative LR decay applied when rebuilding the optimizer")
    p.add_argument("--sigma_start", default=DEFAULT_SIGMA_START, type=float,
                   help="Gaussian smoothing sigma at the first outer block for both volume and query")
    p.add_argument("--lambda_J", default=DEFAULT_LAMBDA_J, type=float)
    p.add_argument("--lambda_b", default=DEFAULT_LAMBDA_B, type=float,
                   help="Bending energy coefficient. Positive values disable magnitude by default")
    p.add_argument("--trace_every", type=int, default=0, help="Period for loss and gradient diagnostics (0 disables)")
    p.add_argument("--lambda_v", type=float,
                   help="Residual weight for MSE; MIND automatically uses one quarter of this value")
    p.add_argument("--jac_eps", default=DEFAULT_JAC_EPS, type=float)
    p.add_argument("--device", default=DEFAULT_DEVICE, help="auto (cuda > mps > cpu), or e.g. cpu, cuda:0, mps")
    p.add_argument("--loss", choices=("mse", "mind", "semantic"), default="mse",
                   help="mse: z-scored MSE against the channel-mean target; "
                        "mind: multichannel MIND against all reference channels; "
                        "semantic: soft Dice on prepared tissue maps")
    p.add_argument("--edge_weight", type=float, default=DEFAULT_EDGE_WEIGHT,
                   help="Fraction of image loss from shape-context MIND (0 to 1)")
    p.add_argument("--edge_mode", choices=("fixed", "warped"), default="fixed",
                   help="Sample fixed CT descriptors or recompute them after 3D sampling")
    p.add_argument("--edge_stride", type=int, default=DEFAULT_EDGE_STRIDE,
                   help="Approximate shape-context lattice spacing in pixels")
    p.add_argument("--seed", type=int, help="Seed for network initialization")
    p.add_argument("--semantic_prefix", help="Path prefix for semantic _starts.npz and _volume.npy")
    p.add_argument("--save_stages", action="store_true",
                   help="Save post-update coordinates at screening and block boundaries")
    p.add_argument("--log_every", default=DEFAULT_LOG_EVERY, type=int)
    p.add_argument("--output_name", default=None,
                   help="Stem for output files (default: stem of reference_path)")
    p.add_argument("--initial_pose_path", help="Initialize directly from this saved pose NPZ")
    p.add_argument("--screen_fraction", type=float, default=DEFAULT_SCREEN_FRACTION,
                   help="Fraction of the update budget between successive halvings")
    p.add_argument("--check_every", type=int, default=DEFAULT_CHECK_EVERY,
                   help="Updates between convergence checks after candidate selection")
    p.add_argument("--patience", type=int, default=DEFAULT_PATIENCE,
                   help="Consecutive checks without significant improvement; zero disables early stopping")
    p.add_argument("--min_delta", type=float, default=DEFAULT_MIN_DELTA,
                   help="Minimum absolute decrease in the monitored regularized loss")
    add_prefilter_arguments(p)
    args = p.parse_args()
    if args.lambda_v is None:
        args.lambda_v = 0.0 if args.lambda_b else DEFAULT_LAMBDA_V
    if args.trace_every < 0 or any(not math.isfinite(v) or v < 0 for v in
                                  (args.lambda_b, args.lambda_v, args.lambda_J)):
        p.error("Loss coefficients and trace interval must be finite and nonnegative")
    if not 0 <= args.edge_weight <= 1 or args.edge_stride < 1:
        p.error("Use edge_weight in [0,1] and positive edge_stride")
    if args.edge_weight and args.loss == "semantic":
        p.error("Edge MIND requires a raw image volume, use mind or mse")
    # FFT is enabled by default, so it must not override an explicit manual start.
    args.init_guess = args.init_guess == "true" or args.initial_pose_path is not None
    if args.loss == "semantic":
        if not args.semantic_prefix or args.initial_pose_path or args.normal_sign or args.row_sign:
            p.error("Semantic training uses --semantic_prefix with its own saved affine starts")
        args.init_guess = True
    return args


def zscore(t, eps=1e-8):
    """Normalize tensor to zero mean and unit std."""
    return (t - t.mean()) / (t.std() + eps)


def save_plane_npz(path, plane, init_xyz, **training_info):
    """Persist fitted plane parameters and initialization metadata."""
    np.savez(
        path,
        p=plane["p"].detach().cpu().numpy().astype(np.float32),
        e1=plane["e1"].detach().cpu().numpy().astype(np.float32),
        e2=plane["e2"].detach().cpu().numpy().astype(np.float32),
        n0=plane["n0"].detach().cpu().numpy().astype(np.float32),
        init_xyz=np.asarray(init_xyz, dtype=np.float32),
        **training_info,
    )


def scheduled_sigma(alt_idx, alt_iters, sigma_start):
    """Linearly decay smoothing sigma to zero over outer blocks."""
    if alt_iters <= 1:
        return 0.0
    progress = alt_idx / float(alt_iters - 1)
    return float(sigma_start * (1.0 - progress))

def target_tensor(ref, sigma, device):
    """(H,W) or (C,H,W) reference -> (1, C, H, W), smoothed in-plane and z-scored per channel."""
    if sigma > 1e-8:
        in_plane = (0,) * (ref.ndim - 2) + (sigma, sigma)    # never blur across channels
        ref = gaussian_filter(ref, sigma=in_plane, mode="nearest").astype(np.float32, copy=False)
    t = torch.from_numpy(ref).to(device).reshape(1, -1, *ref.shape[-2:])
    mean = t.mean(dim=(-2, -1), keepdim=True)
    std = t.std(dim=(-2, -1), keepdim=True)
    return (t - mean) / (std + 1e-8)

def maybe_smooth_array(arr, sigma):
    """Apply isotropic Gaussian smoothing unless sigma is effectively zero."""
    sigma = float(sigma)
    if sigma <= 1e-8:
        return arr
    return gaussian_filter(arr, sigma=sigma, mode="nearest").astype(np.float32, copy=False)


@dataclass
class Candidate:
    rank: int
    initial: torch.Tensor
    network: DisplacementField3D
    optimizer: torch.optim.Adam | None = None
    baseline: torch.Tensor | None = None
    normal: torch.Tensor | None = None

    edge_term: object | None = None
    significant_best: float = math.inf
    stale_checks: int = 0

    def plateau(self, score, min_delta, patience):
        if score < self.significant_best - min_delta:
            self.significant_best, self.stale_checks = score, 0
        else:
            self.stale_checks += 1
        return self.stale_checks >= patience

    def displacement(self, grid, scale):
        h, w = self.initial.shape[-2:]
        delta = (self.network(grid) * scale).reshape(h, w, 3).permute(2, 0, 1)
        return delta.unsqueeze(0)

    def coords(self, grid, scale):
        return self.initial + self.displacement(grid, scale)


def semantic_dice(target, sampled):
    # Neuropil and layers count as compatible classes.
    tissue, neuropil, bodies, layers = sampled.unbind(1)
    compatible = torch.stack([tissue, neuropil + layers, bodies, neuropil + layers], dim=1)
    mass = target.sum((2, 3))
    denom = mass + compatible.sum((2, 3))
    dice = 2 * (target * compatible).sum((2, 3)) / denom.clamp_min(1e-8)
    present = (mass > 0).to(dice.dtype)
    return (dice * present).sum() / present.sum().clamp_min(1), dice[0]


def objective(coords, baseline, normal, volume, normalized_target, sampler, args, edge_term=None, delta=None, trace=None):
    weight = getattr(args, "edge_weight", 0.)
    if weight and edge_term is None:
        raise ValueError("Missing candidate-specific edge descriptors")
    # FFT4 callers pass only the warped-image weights. The CLI supplies all options.
    loss = getattr(args, "loss", "mse")
    dynamic = getattr(args, "edge_mode", "warped") == "warped"
    if weight < 1 or dynamic:
        warped = sampler(volume, coords)
    if weight:
        morphology = edge_term(warped if dynamic else coords)
    if weight == 1:
        data = morphology
    elif loss == "semantic":
        data = 1 - semantic_dice(normalized_target, warped)[0]
    elif loss == "mind":
        data = mind_loss_2d_multichannel(zscore(warped), normalized_target,
                                         patch_radius=1, dilation=1)
    else:
        data = F.mse_loss(zscore(warped), normalized_target)
    if 0 < weight < 1:
        data = (1-weight)*data + weight*morphology
    jac = neg_Jdet_loss(coords, ref_normal=normal, eps=args.jac_eps)
    total = data + args.lambda_J * jac
    lambda_v = getattr(args, "lambda_v", 0.) * (0.25 if loss == "mind" else 1.0)
    if lambda_v or trace is not None:
        residual = magnitude_loss(coords - baseline)
        total = total + lambda_v * residual
    coefficient = getattr(args, "lambda_b", 0.)
    if coefficient or trace is not None:
        # Differentiate the displacement directly to avoid cancellation on large coordinates.
        bend = bending_map(delta if delta is not None else coords - baseline).mean()
        if coefficient:
            total = total + coefficient * bend
    if trace is not None:
        parts = dict(similarity=data, bending=bend, jacobian=jac, magnitude=residual)
        trace["total"] = total.item()
        for key, component in parts.items():
            trace[key] = component.item()
            grads = torch.autograd.grad(component, trace["params"], retain_graph=True)
            trace["grad_"+key] = torch.sqrt(sum(g.square().sum() for g in grads)).item()
        trace.pop("params")
    return total


@torch.no_grad()
def evaluate(candidate, grid, scale, volume, normalized_target, sampler, args):
    delta = candidate.displacement(grid, scale)
    coords = candidate.initial + delta
    if not torch.isfinite(coords).all():
        return math.inf, coords
    plane = fit_rigid_plane_to_coords(coords, upward_facing=not args.init_guess)
    loss = objective(coords, plane["coords"], plane["n0"], volume, normalized_target, sampler, args, candidate.edge_term, delta)
    return loss.item(), coords


def main():
    args = parse_args()
    if args.alt_iters <= 0:
        raise ValueError("--alt_iters must be positive")
    if args.epochs_per_alt <= 0:
        raise ValueError("--epochs_per_alt must be positive")

    if not 0 < args.screen_fraction <= 1:
        raise ValueError("--screen_fraction must be in (0, 1]")
    if args.check_every < 1 or args.patience < 0 or not np.isfinite(args.min_delta) or args.min_delta < 0:
        raise ValueError("Expected positive check_every and nonnegative patience and finite min_delta")

    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    effective_lambda_v = args.lambda_v * (0.25 if args.loss == "mind" else 1.0)
    print(f"Loss={args.loss}, configured lambda_v={args.lambda_v:g}, effective lambda_v={effective_lambda_v:g}")
    device = resolve_device(args.device)

    if args.output_name is None:
        args.output_name = os.path.splitext(os.path.basename(args.reference_path))[0]
        if args.loss == "semantic":
            args.output_name += "_semantic_nn"
        if args.edge_weight:
            args.output_name += f"_{args.loss}_edge{args.edge_weight:g}"
            if args.edge_mode == "warped":
                args.output_name += "_warped"
        if args.lambda_b:
            args.output_name += f"_bend{args.lambda_b:g}"
    coords_path = os.path.join(DATA_DIR, f"{args.output_name}_coords.npy")
    residual_path = os.path.join(DATA_DIR, f"{args.output_name}_residual.npy")
    baseline_path = os.path.join(DATA_DIR, f"{args.output_name}_baseline.npy")
    plane_path = os.path.join(DATA_DIR, f"{args.output_name}_plane_fit.npz")
    fig_path = os.path.join(FIG_DIR, f"{args.output_name}_result.png")

    vol_np = np.load(args.volume_path).astype(np.float32)
    ref_np = np.load(args.reference_path).astype(np.float32)
    vol_shape = vol_np.shape
    H, W = reference_hw(ref_np.shape)

    grid = generate_grid2D_tensor((H, W)).to(device)
    grid_batch = grid.permute(1, 2, 0).reshape(H * W, 2)
    scale_factor = torch.tensor(vol_shape, device=device, dtype=torch.float32)

    st = SpatialTransformerCoords3D(vol_shape).to(device)
    init_xyz = tuple(default if value is None else value for value, default in zip(
        (args.init_x, args.init_y, args.init_z), (DEFAULT_INIT_X, DEFAULT_INIT_Y, DEFAULT_INIT_Z)
    ))
    if (args.normal_sign or args.row_sign) and not args.init_guess:
        raise ValueError("Pose search constraints require --init_guess true or --initial_pose_path")
    if args.loss == "semantic":
        from edge_detection import apply_affine, lift_to_3d
        with np.load(args.semantic_prefix + "_starts.npz") as prepared:
            if tuple(prepared["shape"]) != vol_shape or prepared["target"].shape != (4, H, W):
                raise ValueError("Semantic maps do not match input dimensions")
            poses = prepared["poses"]
            affines = prepared["affines"]
            target_full = torch.from_numpy(prepared["target"])[None].to(device)
        starts = []
        for values, affine in zip(poses, affines, strict=True):
            coords = lift_to_3d(Pose.from_6dof(values), lambda q: apply_affine(affine, q), (H, W))
            starts.append(torch.as_tensor(coords, dtype=torch.float32, device=device).permute(2, 0, 1)[None])
    elif args.init_guess:
        path = args.initial_pose_path or initial_pose_path(args.reference_path, args.normal_sign, args.row_sign, fft_options(args))
        if args.initial_pose_path is None and not path.exists():
            hint = optional_init_xyz(args.init_x, args.init_y, args.init_z, vol_shape[2])
            write_initial_pose(path, vol_np, ref_np, hint, **search_options_from_args(args))
        first = load_initial_pose(path, vol_shape, (H, W))
        with np.load(path) as saved:
            poses = ([Pose.from_6dof(row) for row in saved["candidate_poses"]]
                     if "candidate_poses" in saved else [first])
        if not poses:
            raise ValueError(f"No initial poses in {path}")
        if args.normal_sign or args.row_sign:
            for pose in poses:
                rotation = pose.rotation.as_matrix()
                if not orientation_matches(rotation[2, 2], rotation[0, 0], args.normal_sign, args.row_sign):
                    raise ValueError(f"Saved pose in {path} conflicts with the requested orientation signs")
        starts = [torch.from_numpy(plane_coords((H, W), pose.center, pose.rotation.as_matrix()))
                  .permute(2, 0, 1).unsqueeze(0).to(device) for pose in poses]
        print(f"Using {len(starts)} initial pose(s) from {path}")
    else:
        if args.normal_sign or args.row_sign:
            for pose in poses:
                rotation = pose.rotation.as_matrix()
                if not orientation_matches(rotation[2, 2], rotation[0, 0], args.normal_sign, args.row_sign):
                    raise ValueError(f"Saved pose in {path} conflicts with the requested orientation signs")
        starts = [build_initial_coords_tensor((H, W), init_xyz, device=device)]
    if ref_np.ndim == 3 and args.loss == "mse":
        ref_np = ref_np.mean(axis=0)

    if args.seed is not None:
        torch.manual_seed(args.seed)
    template = DisplacementField3D(hidden_list=[64, 64, 64], zero_init_output=True).to(device)
    active = [Candidate(rank, start, deepcopy(template)) for rank, start in enumerate(starts, 1)]
    del starts, template
    vol_full_t = torch.from_numpy(vol_np).to(device).permute(2, 0, 1)[None, None]
    if args.loss == "semantic":
        maps = np.load(args.semantic_prefix + "_volume.npy", mmap_mode="c")
        if maps.ndim != 4 or maps.shape[0] != 4 or maps.shape[2:] != vol_shape[:2]:
            raise ValueError("Expected CT maps with shape (4, depth, rows, columns)")
        # Normalized coordinates span the same physical endpoints on both depth grids.
        train_volume = torch.from_numpy(maps)[None].to(device)
        with torch.no_grad():
            for cand in active:
                initial_score, _ = semantic_dice(target_full, st(train_volume, cand.initial))
                print(f"Candidate {cand.rank} initial 3D overlap={initial_score.item():.6f}")
    else:
        train_volume = vol_full_t
        target_full = target_tensor(ref_np, 0.0, device)
    if args.edge_weight:
        import edge_mind
        print(f"Edge MIND weight={args.edge_weight}, stride={args.edge_stride}")
        prepare_edges = edge_mind.prepare_warped if args.edge_mode == "warped" else edge_mind.prepare
        prepare_edges(ref_np, vol_full_t, st, active, args.edge_stride)
    budget = args.alt_iters * args.epochs_per_alt
    interval = Fraction(str(args.screen_fraction)) * budget
    candidate_count = len(active)
    screen_steps, screen_losses = [], []
    terminal_losses = np.full(candidate_count, np.inf)
    terminal_steps = np.zeros(candidate_count, dtype=int)
    terminal_reasons = [""] * candidate_count
    winning_rank = None
    winning_loss = math.inf
    current_coords = None
    traces = []

    for alt_idx in range(args.alt_iters):
        sigma = scheduled_sigma(alt_idx, args.alt_iters, args.sigma_start)
        if args.loss == "semantic":
            # Prepared soft maps already include Gaussian smoothing.
            vol_t, target_t = train_volume, target_full
        else:
            vol_t = (torch.from_numpy(maybe_smooth_array(vol_np, sigma)).to(device)
                     .permute(2, 0, 1)[None, None]) if sigma else vol_full_t
            target_t = target_tensor(ref_np, sigma, device) if sigma else target_full
        for cand in active:
            with torch.no_grad():
                plane = fit_rigid_plane_to_coords(cand.coords(grid_batch, scale_factor),
                                                  upward_facing=not args.init_guess)
            cand.baseline, cand.normal = plane["coords"], plane["n0"]
            cand.optimizer = torch.optim.Adam(cand.network.parameters(), lr=args.lr * args.lr_decay**alt_idx,
                                              amsgrad=True)
        for epoch_idx in range(args.epochs_per_alt):
            step = alt_idx * args.epochs_per_alt + epoch_idx + 1
            for cand in active:
                delta = cand.displacement(grid_batch, scale_factor)
                coords = cand.initial + delta
                trace = None
                if args.trace_every and ((step-1) % args.trace_every == 0 or step == budget):
                    trace = dict(step=step-1, rank=cand.rank, params=list(cand.network.parameters()))
                    traces.append(trace)
                loss = objective(coords, cand.baseline, cand.normal, vol_t, target_t, st, args,
                                 cand.edge_term, delta, trace)
                cand.optimizer.zero_grad()
                loss.backward()
                cand.optimizer.step()
                if epoch_idx % args.log_every == 0 or epoch_idx + 1 == args.epochs_per_alt:
                    print(f"[alt {alt_idx+1}, candidate {cand.rank}, step {step}/{budget}] loss={loss.item():.5g}")

            # Crossing a fractional boundary rounds it up to a whole update.
            prune = (len(active) > 1 and step < budget and
                     step // interval > (step - 1) // interval)
            monitor = args.patience > 0 and step % args.check_every == 0
            if args.save_stages and (prune or epoch_idx + 1 == args.epochs_per_alt):
                with torch.no_grad():
                    for cand in active:
                        snapshot = cand.coords(grid_batch, scale_factor)[0].permute(1, 2, 0)
                        name = f"{args.output_name}_rank{cand.rank}_step{step}.npy"
                        np.save(os.path.join(DATA_DIR, name), snapshot.cpu().numpy())
            if not (prune or monitor or step == budget):
                continue

            continuing = []
            stopped = []
            round_scores = np.full(candidate_count, np.nan)
            for cand in active:
                score, sampled_coords = evaluate(cand, grid_batch, scale_factor, train_volume,
                                                 target_full, st, args)
                round_scores[cand.rank - 1] = score
                entry = (score, cand.rank, cand, sampled_coords)
                if not math.isfinite(score):
                    stopped.append((entry, "nonfinite"))
                elif step == budget:
                    stopped.append((entry, "step_limit"))
                elif monitor and cand.plateau(score, args.min_delta, args.patience):
                    stopped.append((entry, "converged"))
                else:
                    continuing.append(entry)

            if prune:
                continuing.sort(key=lambda entry: (entry[0], entry[1]))
                keep = (len(continuing) + 1) // 2
                stopped.extend((entry, "pruned") for entry in continuing[keep:])
                continuing = continuing[:keep]
                screen_steps.append(step)
                screen_losses.append(round_scores)
                print(f"Halving at step {step}: continuing ranks {[entry[1] for entry in continuing]}")

            for (score, rank, _, sampled_coords), reason in stopped:
                terminal_losses[rank-1] = score
                terminal_steps[rank-1] = step
                terminal_reasons[rank-1] = reason
                print(f"Candidate {rank} stopped at {step}: {reason}, loss={score:.6g}")
                if math.isfinite(score) and (winning_rank is None or
                                             (score, rank) < (winning_loss, winning_rank)):
                    winning_loss, winning_rank, current_coords = score, rank, sampled_coords
            active = [entry[2] for entry in continuing]
            if not active:
                break
        if not active:
            break

    if winning_rank is None:
        raise ValueError("No candidate finished with a finite loss")
    output_step = terminal_steps[winning_rank-1]
    reason = terminal_reasons[winning_rank-1]
    print(f"Selected candidate {winning_rank}: {reason} at step {output_step}, loss={winning_loss:.6g}")
    final_plane = fit_rigid_plane_to_coords(current_coords, upward_facing=not args.init_guess)
    final_baseline = final_plane["coords"].to(device=device, dtype=torch.float32)
    final_residual = current_coords - final_baseline
    warped_pose_only = st(vol_full_t, final_baseline)
    warped_final = st(vol_full_t, current_coords)

    coords_np = current_coords.squeeze(0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
    residual_np = final_residual.squeeze(0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
    baseline_np = final_baseline.squeeze(0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
    warped_pose_np = warped_pose_only.squeeze().detach().cpu().numpy()
    warped_np = warped_final.squeeze().detach().cpu().numpy()

    if traces:
        import csv
        with open(os.path.join(DATA_DIR, args.output_name+"_trace.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(traces[0]))
            writer.writeheader()
            writer.writerows(traces)
    np.save(coords_path, coords_np)
    np.save(residual_path, residual_np)
    np.save(baseline_path, baseline_np)
    save_plane_npz(plane_path, final_plane, init_xyz, loss_type=args.loss,
                   edge_weight=args.edge_weight, edge_stride=args.edge_stride, edge_mode=args.edge_mode,
                   lambda_b=args.lambda_b, lambda_J=args.lambda_J, jac_eps=args.jac_eps,
                   configured_lambda_v=args.lambda_v, effective_lambda_v=effective_lambda_v,
                   selected_rank=winning_rank,
                   screen_steps=np.asarray(screen_steps, dtype=int),
                   screen_losses=np.asarray(screen_losses).reshape(-1, candidate_count),
                   terminal_losses=terminal_losses, terminal_steps=terminal_steps,
                   terminal_reasons=np.asarray(terminal_reasons), selected_loss=winning_loss,
                   steps_run=output_step, last_global_step=step, output_step=output_step, stop_reason=reason)

    print(f"Saved coordinates: {coords_path}  shape={coords_np.shape}")
    print(f"Saved residuals:   {residual_path}  shape={residual_np.shape}")
    print(f"Saved baseline:    {baseline_path}  shape={baseline_np.shape}")
    print(f"Saved plane fit:   {plane_path}")
    print(f"Final rigid plane: {plane_params_to_string(final_plane)}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
    reference_preview = ref_np.mean(axis=0) if ref_np.ndim == 3 else ref_np
    axes[0].imshow(reference_preview, cmap="gray", aspect="equal")
    axes[0].set_title("Reference (channel mean)" if ref_np.ndim == 3 else "Reference (target)")
    axes[0].axis("off")
    axes[1].imshow(warped_pose_np, cmap="gray", aspect="equal")
    axes[1].set_title("Pose-only reconstruction")
    axes[1].axis("off")
    axes[2].imshow(warped_np, cmap="gray", aspect="equal")
    axes[2].set_title("Pose + deformation")
    axes[2].axis("off")
    fig.text(0.02, 0.02, plane_params_to_string(final_plane), fontsize=8, family="monospace")
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure:      {fig_path}")


if __name__ == "__main__":
    main()
