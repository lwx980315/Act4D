#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
# Modified for Act4D from hustvl/4DGaussians.
"""Edit-Aware Geometric Regularization (EAGR) for single-view action editing."""

import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from gaussian_renderer import render
from scene.gaussian_model import GaussianModel


def depth_partition(edited_depth, reference_depth, gamma, downscale, image_size):
    """Build complementary stability and motion weights in the edited view."""

    def downsample(depth):
        if downscale <= 1:
            return depth
        return F.interpolate(
            depth[None, None],
            scale_factor=1.0 / downscale,
            mode="bilinear",
            align_corners=True,
        )[0, 0]

    delta = (downsample(edited_depth) - downsample(reference_depth)).abs()
    stability = torch.exp(-gamma * delta)
    motion = 1.0 - stability
    if motion.shape != image_size:
        motion = F.interpolate(
            motion[None, None], size=image_size, mode="bilinear", align_corners=True
        )[0, 0]
    return stability, motion


@torch.no_grad()
def _frozen_base_deformed_means(base_gaussians, gaussians, time_value):
    """Evaluate the frozen pre-edit deformation field at current Gaussians.

    The frozen field is continuous in canonical 3D, so it also supplies a
    base motion for Gaussians added in either stage without relying on
    matching Gaussian indices across models.
    """
    xyz = gaussians.get_xyz.detach()
    time_tensor = torch.full(
        (xyz.shape[0], 1),
        float(time_value),
        device=xyz.device,
        dtype=xyz.dtype,
    )
    means, _, _, _, _ = base_gaussians._deformation(
        xyz,
        gaussians._scaling.detach(),
        gaussians._rotation.detach(),
        gaussians._opacity.detach(),
        gaussians.get_features.detach(),
        time_tensor,
    )
    return means


# EAGR helper: lift the dynamic gate to visible Gaussians.


@torch.no_grad()
def _project_edit_scores_to_gaussians(
    deformed_means, camera, rendered_depth, edit_score_map, visibility_filter
):
    """Lift a cam29 edit score to Gaussians and identify front contributors."""
    n = int(deformed_means.shape[0])
    device = deformed_means.device
    dtype = deformed_means.dtype
    score = torch.zeros(n, device=device, dtype=dtype)
    front = torch.zeros(n, device=device, dtype=torch.bool)
    if n == 0:
        return score, front

    depth = rendered_depth.squeeze().detach()
    edit_score_map = edit_score_map.squeeze().detach()
    height, width = edit_score_map.shape[-2:]
    ones = torch.ones((n, 1), device=device, dtype=dtype)
    homogeneous = torch.cat([deformed_means.detach(), ones], dim=1)
    clip = homogeneous @ camera.full_proj_transform.to(device=device, dtype=dtype)
    view = homogeneous @ camera.world_view_transform.to(device=device, dtype=dtype)
    w = clip[:, 3]
    ndc = clip[:, :3] / w.unsqueeze(1).clamp_min(1e-7)
    x = torch.round((ndc[:, 0] + 1.0) * 0.5 * (width - 1)).long()
    y = torch.round((ndc[:, 1] + 1.0) * 0.5 * (height - 1)).long()
    valid = (
        (w > 0)
        & (x >= 0)
        & (x < width)
        & (y >= 0)
        & (y < height)
        & visibility_filter.detach().bool()
    )
    ids = torch.nonzero(valid, as_tuple=False).squeeze(1)
    if ids.numel() == 0:
        return score, front

    score[ids] = edit_score_map[y[ids], x[ids]].to(dtype=dtype)
    sampled_depth = depth[y[ids], x[ids]]
    z = view[ids, 2]
    tolerance = 0.045 + 0.025 * sampled_depth.abs()
    close = (sampled_depth > 1e-6) & ((z - sampled_depth).abs() <= tolerance)
    front[ids] = close
    return score, front


# EAGR confidence-gated one-hop transfer.


class EAGRTransferMatcher:
    """One-hop matcher based on canonical proximity and base co-motion."""

    def __init__(
        self,
        k=4,
        candidate_k=12,
        samples=3,
        rebuild_interval=1000,
        rebuild_growth=0.05,
        dynamic_quantile=0.65,
    ):
        self.k = max(1, int(k))
        self.candidate_k = max(self.k, int(candidate_k))
        self.samples = max(3, int(samples))
        self.rebuild_interval = max(1, int(rebuild_interval))
        self.rebuild_growth = max(0.0, float(rebuild_growth))
        self.dynamic_quantile = min(0.99, max(0.0, float(dynamic_quantile)))
        self.count = -1
        self.last_step = -(10**9)
        self.indices = None
        self.weights = None
        self.raw_affinity = None
        self.base_motion_score = None
        self.dynamic_threshold = 0.0

    @torch.no_grad()
    def maybe_rebuild(self, gaussians, base_gaussians, relative_step):
        xyz = gaussians.get_xyz
        n = int(xyz.shape[0])
        if self.indices is not None:
            elapsed = int(relative_step) - self.last_step
            count_change = abs(n - self.count) / float(max(1, self.count))
            cache_safe = n >= self.count
            if (
                cache_safe
                and elapsed < self.rebuild_interval
                and count_change < self.rebuild_growth
            ):
                return False
        if n < 2:
            self.indices = None
            self.weights = None
            self.raw_affinity = None
            self.base_motion_score = None
            self.count = n
            self.last_step = int(relative_step)
            return False

        from scipy.spatial import cKDTree

        points = xyz.detach().float().cpu().numpy()
        query_k = min(self.candidate_k + 1, n)
        tree = cKDTree(points)
        distances, candidates = tree.query(points, k=query_k, workers=-1)
        if query_k == 2:
            distances = distances[:, None] if distances.ndim == 1 else distances
            candidates = candidates[:, None] if candidates.ndim == 1 else candidates
        distances = np.asarray(distances[:, 1:], dtype=np.float32)
        candidates = np.asarray(candidates[:, 1:], dtype=np.int64)

        trajectories = []
        for time_value in np.linspace(0.0, 1.0, self.samples, dtype=np.float32):
            base_means = _frozen_base_deformed_means(base_gaussians, gaussians, float(time_value))
            trajectories.append(base_means.float().cpu().numpy())
        trajectories = np.stack(trajectories, axis=1).astype(np.float32)
        base_displacement = trajectories - points[:, None, :]
        dynamic_score = np.sqrt(
            np.mean(np.sum(np.square(base_displacement), axis=-1), axis=1)
        ).astype(np.float32)

        candidate_displacement = base_displacement[candidates]
        motion_difference = np.sqrt(
            np.mean(
                np.sum(
                    np.square(base_displacement[:, None, :, :] - candidate_displacement),
                    axis=-1,
                ),
                axis=-1,
            )
        )
        spatial_scale = np.maximum(distances[:, -1:], 1e-6)
        motion_scale = np.maximum(np.median(motion_difference, axis=1, keepdims=True), 1e-5)
        affinity = np.exp(
            -np.square(distances / spatial_scale) - np.square(motion_difference / motion_scale)
        ).astype(np.float32)

        out_k = min(self.k, affinity.shape[1])
        top = np.argpartition(-affinity, out_k - 1, axis=1)[:, :out_k]
        selected_affinity = np.take_along_axis(affinity, top, axis=1)
        selected_indices = np.take_along_axis(candidates, top, axis=1)
        order = np.argsort(-selected_affinity, axis=1)
        selected_affinity = np.take_along_axis(selected_affinity, order, axis=1)
        selected_indices = np.take_along_axis(selected_indices, order, axis=1)
        selected_weights = selected_affinity + 1e-12
        selected_weights /= np.maximum(selected_weights.sum(axis=1, keepdims=True), 1e-12)

        device = xyz.device
        self.indices = torch.from_numpy(selected_indices.astype(np.int64)).to(device=device)
        self.weights = torch.from_numpy(selected_weights).to(device=device)
        self.raw_affinity = torch.from_numpy(selected_affinity).to(device=device)
        self.base_motion_score = torch.from_numpy(dynamic_score).to(device=device)
        self.dynamic_threshold = float(np.quantile(dynamic_score, self.dynamic_quantile))
        self.count = n
        self.last_step = int(relative_step)
        return True


def rigid_transfer_loss(
    transfer,
    deformed_means,
    base_means,
    score,
    front,
    teacher_threshold,
    opt,
    compute_loss,
):
    """Fit confidence-gated local rigid transforms for hidden students."""
    teachers = transfer["teachers"]
    neighbors = transfer["neighbors"]
    valid_pair = transfer["valid_pair"]
    pair_weight = transfer["pair_weight"]
    cache = transfer["cache"]

    fit_k = min(
        max(1, int(getattr(opt, "eagr_motion_transfer_fit_k", 4))),
        int(neighbors.shape[1]),
    )
    fit_neighbors = neighbors[:, :fit_k]
    local_ids = torch.cat([teachers[:, None], fit_neighbors], dim=1)
    local_visible = front[local_ids] & (score[local_ids] >= teacher_threshold)
    teacher_weight = torch.ones(
        (teachers.shape[0], 1),
        device=deformed_means.device,
        dtype=deformed_means.dtype,
    )
    local_weight = torch.cat(
        [
            teacher_weight,
            cache.weights[teachers, :fit_k].to(deformed_means.dtype),
        ],
        dim=1,
    )
    local_weight = local_weight * local_visible.to(local_weight.dtype)
    local_count = local_visible.sum(dim=1)
    local_weight = local_weight / local_weight.sum(dim=1, keepdim=True).clamp_min(1e-6)

    source = base_means[local_ids].detach()
    target = deformed_means[local_ids].detach()
    source_mean = (local_weight[..., None] * source).sum(dim=1)
    target_mean = (local_weight[..., None] * target).sum(dim=1)
    source_centered = source - source_mean[:, None, :]
    target_centered = target - target_mean[:, None, :]
    covariance = torch.einsum(
        "tpi,tp,tpj->tij",
        source_centered,
        local_weight,
        target_centered,
    )
    u, singular_values, vh = torch.linalg.svd(covariance)
    rotation = u @ vh
    determinant = torch.det(rotation)
    correction = (
        torch.eye(3, device=rotation.device, dtype=rotation.dtype)
        .unsqueeze(0)
        .repeat(rotation.shape[0], 1, 1)
    )
    correction[:, 2, 2] = torch.where(
        determinant < 0,
        -torch.ones_like(determinant),
        torch.ones_like(determinant),
    )
    rotation = u @ correction @ vh
    fit_valid = (
        (local_count >= 3)
        & torch.isfinite(rotation).all(dim=(1, 2))
        & torch.isfinite(singular_values).all(dim=1)
    )

    # A dimensionless explanatory error: rigid-fit residual divided by the
    # visible neighborhood's edit displacement.  It is independent of scene
    # units and becomes small only when a coherent transform explains the edit.
    rigid_local = torch.einsum("tpi,tij->tpj", source_centered, rotation) + target_mean[:, None, :]
    rigid_error = (local_weight * (rigid_local - target).norm(dim=-1)).sum(dim=1)
    visible_motion = (local_weight * (target - source).norm(dim=-1)).sum(dim=1)
    normalized_fit_error = rigid_error / visible_motion.clamp_min(1e-6)

    fit_tau = max(
        float(
            getattr(
                opt,
                "eagr_motion_transfer_fit_confidence_tau",
                0.25,
            )
        ),
        1e-6,
    )
    fit_confidence = torch.exp(-torch.square(normalized_fit_error / fit_tau))
    if not opt.eagr_motion_transfer_use_fit_confidence:
        fit_confidence = torch.ones_like(fit_confidence)
    min_confidence = float(
        getattr(
            opt,
            "eagr_motion_transfer_min_fit_confidence",
            0.10,
        )
    )
    fit_confidence = torch.where(
        fit_valid & torch.isfinite(fit_confidence) & (fit_confidence >= min_confidence),
        fit_confidence,
        torch.zeros_like(fit_confidence),
    )

    base_student = base_means[neighbors].detach()
    rigid_target = (
        torch.einsum(
            "tki,tij->tkj",
            base_student - source_mean[:, None, :],
            rotation,
        )
        + target_mean[:, None, :]
    )
    fitted_target = rigid_target.detach()
    valid_pair = valid_pair & (fit_confidence[:, None] > 0)

    confidence_per_pair = fit_confidence[:, None].expand_as(pair_weight)
    denominator = (pair_weight * valid_pair.to(pair_weight.dtype)).sum().clamp_min(1e-6)
    weighted = deformed_means.sum() * 0.0
    if compute_loss:
        per_pair = F.smooth_l1_loss(
            deformed_means[neighbors],
            fitted_target,
            reduction="none",
            beta=0.005,
        ).mean(dim=-1)
        # Keep confidence out of the denominator so a uniformly uncertain
        # frame produces a genuinely weaker auxiliary gradient.
        weighted = (
            pair_weight * valid_pair.to(pair_weight.dtype) * confidence_per_pair * per_pair
        ).sum() / denominator
    return {
        "loss": weighted,
        "rigid_fits": int(fit_valid.sum().item()),
        "fit_confidence": fit_confidence.detach(),
        "valid_pair": valid_pair,
        "confidence_per_pair": confidence_per_pair.detach(),
        "fit_error": normalized_fit_error.detach(),
    }


def motion_transfer(
    cache,
    gaussians,
    base_gaussians,
    deformed_means,
    camera,
    rendered_depth,
    motion_score_map,
    visibility_filter,
    opt,
    relative_step,
    compute_loss,
):
    """Create confidence-weighted hidden support and rigid motion targets."""
    rebuilt = cache.maybe_rebuild(gaussians, base_gaussians, relative_step)
    zero = deformed_means.sum() * 0.0
    support = torch.zeros(
        deformed_means.shape[0],
        device=deformed_means.device,
        dtype=deformed_means.dtype,
    )
    empty_stats = {
        "teachers": 0,
        "pairs": 0,
        "pairs_before_confidence": 0,
        "students": 0,
        "rigid_fits": 0,
        "fit_confidence_mean": 0.0,
        "fit_confidence_active": 0.0,
        "fit_error_mean": 0.0,
        "support_mean": 0.0,
        "support_max": 0.0,
        "dynamic_floor": 0.0,
        "rebuilt": rebuilt,
    }
    if cache.indices is None or cache.count <= 0:
        return zero, support, empty_stats

    score, front = _project_edit_scores_to_gaussians(
        deformed_means,
        camera,
        rendered_depth,
        motion_score_map,
        visibility_filter,
    )
    base_means = _frozen_base_deformed_means(base_gaussians, gaussians, float(camera.time))
    residual = deformed_means - base_means.detach()
    residual_norm = residual.detach().norm(dim=-1)
    usable_count = min(cache.count, int(deformed_means.shape[0]))
    teacher_threshold = float(getattr(opt, "eagr_motion_transfer_teacher_threshold", 0.10))
    min_residual = float(getattr(opt, "eagr_motion_transfer_min_residual", 0.0005))
    min_base_motion = float(getattr(opt, "eagr_motion_transfer_min_base_motion", 0.001))
    dynamic_floor = max(min_base_motion, cache.dynamic_threshold)
    teacher_mask = (
        front[:usable_count]
        & (score[:usable_count] >= teacher_threshold)
        & (residual_norm[:usable_count] >= min_residual)
        & (cache.base_motion_score[:usable_count] >= dynamic_floor)
    )
    teachers = torch.nonzero(teacher_mask, as_tuple=False).squeeze(1)
    max_teachers = int(getattr(opt, "eagr_motion_transfer_max_teachers", 512))
    if teachers.numel() > max_teachers:
        priority = score[teachers] * residual_norm[teachers].detach()
        teachers = teachers[torch.topk(priority, max_teachers).indices]
    if teachers.numel() == 0:
        empty_stats["dynamic_floor"] = dynamic_floor
        return zero, support, empty_stats

    neighbors = cache.indices[teachers]
    raw_affinity = cache.raw_affinity[teachers]
    min_affinity = float(getattr(opt, "eagr_motion_transfer_min_affinity", 0.05))
    valid_pair = (
        (~front[neighbors])
        & (cache.base_motion_score[neighbors] >= dynamic_floor)
        & (raw_affinity >= min_affinity)
    )
    pairs_before_confidence = int(valid_pair.sum().item())
    if pairs_before_confidence == 0:
        empty_stats["teachers"] = int(teachers.numel())
        empty_stats["dynamic_floor"] = dynamic_floor
        return zero, support, empty_stats

    pair_weight = (
        cache.weights[teachers].to(deformed_means.dtype)
        * raw_affinity.to(deformed_means.dtype)
        * score[teachers].detach().unsqueeze(1)
    )

    transfer = {
        "teachers": teachers,
        "neighbors": neighbors,
        "valid_pair": valid_pair,
        "pair_weight": pair_weight,
        "cache": cache,
    }
    rigid_result = rigid_transfer_loss(
        transfer,
        deformed_means,
        base_means,
        score,
        front,
        teacher_threshold,
        opt,
        compute_loss,
    )
    transfer_loss = rigid_result["loss"]
    rigid_fits = rigid_result["rigid_fits"]
    fit_confidence = rigid_result["fit_confidence"]
    valid_pair = rigid_result["valid_pair"]
    confidence_per_pair = rigid_result["confidence_per_pair"]
    fit_error = rigid_result["fit_error"]

    pair_count = int(valid_pair.sum().item())
    if pair_count == 0:
        empty_stats.update(
            {
                "teachers": int(teachers.numel()),
                "pairs_before_confidence": pairs_before_confidence,
                "rigid_fits": rigid_fits,
                "fit_confidence_mean": float(fit_confidence.mean().item()),
                "fit_confidence_active": float((fit_confidence > 0).float().mean().item()),
                "fit_error_mean": float(fit_error.mean().item()),
                "dynamic_floor": dynamic_floor,
            }
        )
        return zero, support, empty_stats

    flat_student = neighbors[valid_pair]
    flat_confidence = (pair_weight * confidence_per_pair)[valid_pair].detach()
    support.index_add_(0, flat_student, flat_confidence)
    support.clamp_(0.0, 1.0)

    positive_support = support[support > 0]
    stats = {
        "teachers": int(teachers.numel()),
        "pairs": pair_count,
        "pairs_before_confidence": pairs_before_confidence,
        "students": int(torch.unique(flat_student).numel()),
        "rigid_fits": rigid_fits,
        "fit_confidence_mean": float(fit_confidence.mean().item()),
        "fit_confidence_active": float((fit_confidence > 0).float().mean().item()),
        "fit_error_mean": float(fit_error.mean().item()),
        "support_mean": (
            float(positive_support.mean().item()) if positive_support.numel() > 0 else 0.0
        ),
        "support_max": float(support.max().item()),
        "dynamic_floor": dynamic_floor,
        "rebuilt": rebuilt,
    }
    return transfer_loss, support.detach(), stats


@torch.no_grad()
def project_support(
    deformed_means,
    support,
    camera,
    rendered_depth,
    dilation_kernel,
):
    """Project hidden-Gaussian support into an EAGR replay view."""
    depth = rendered_depth.squeeze().detach()
    height, width = depth.shape[-2:]
    support_map = torch.zeros(
        (height * width,),
        device=deformed_means.device,
        dtype=deformed_means.dtype,
    )
    active = torch.nonzero(support > 0, as_tuple=False).squeeze(1)
    if active.numel() == 0:
        return support_map.reshape(height, width)

    points = deformed_means[active].detach()
    ones = torch.ones((points.shape[0], 1), device=points.device, dtype=points.dtype)
    homogeneous = torch.cat([points, ones], dim=1)
    if isinstance(camera, dict):
        # PanopticSports stores the CUDA rasterization camera in a dictionary,
        # whereas DyNeRF passes a Camera/MiniCam object directly.
        raster_camera = camera["camera"]
        projection = raster_camera.projmatrix
        world_view = raster_camera.viewmatrix
    else:
        projection = camera.full_proj_transform
        world_view = camera.world_view_transform
    projection = projection.to(device=points.device, dtype=points.dtype)
    world_view = world_view.to(device=points.device, dtype=points.dtype)
    if projection.ndim == 3 and projection.shape[0] == 1:
        projection = projection[0]
    if world_view.ndim == 3 and world_view.shape[0] == 1:
        world_view = world_view[0]
    clip = homogeneous @ projection
    view = homogeneous @ world_view
    w = clip[:, 3]
    ndc = clip[:, :3] / w.unsqueeze(1).clamp_min(1e-7)
    x = torch.round((ndc[:, 0] + 1.0) * 0.5 * (width - 1)).long()
    y = torch.round((ndc[:, 1] + 1.0) * 0.5 * (height - 1)).long()
    valid = (w > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    ids = torch.nonzero(valid, as_tuple=False).squeeze(1)
    if ids.numel() == 0:
        return support_map.reshape(height, width)

    sampled_depth = depth[y[ids], x[ids]]
    z = view[ids, 2]
    tolerance = 0.045 + 0.025 * sampled_depth.abs()
    front = (sampled_depth > 1e-6) & ((z - sampled_depth).abs() <= tolerance)
    ids = ids[front]
    if ids.numel() == 0:
        return support_map.reshape(height, width)
    pixels = y[ids] * width + x[ids]
    support_map.scatter_add_(0, pixels, support[active[ids]])
    support_map.clamp_(0.0, 1.0)
    support_map = support_map.reshape(1, 1, height, width)
    kernel = max(1, int(dilation_kernel))
    if kernel % 2 == 0:
        kernel += 1
    if kernel > 1:
        support_map = F.max_pool2d(
            support_map,
            kernel_size=kernel,
            stride=1,
            padding=kernel // 2,
        )
    return support_map.squeeze(0).squeeze(0)


def build_frozen_base(gaussians, dataset, hyper, checkpoint_int, load_iteration_suffix=""):
    """Load and freeze the pretrained 4DGS used by EAGR."""
    g = GaussianModel(dataset.sh_degree, hyper)
    xyz_max = gaussians._xyz.detach().max(dim=0).values
    xyz_min = gaussians._xyz.detach().min(dim=0).values
    g._deformation.deformation_net.set_aabb(xyz_max, xyz_min)
    iter_folder = "iteration_" + str(checkpoint_int) + str(load_iteration_suffix)
    ply_path = os.path.join(dataset.model_path, "point_cloud", iter_folder, "point_cloud.ply")
    dpath = os.path.join(dataset.model_path, "point_cloud", iter_folder)
    g.load_ply(ply_path)
    g.load_model(dpath)
    # EAGR compares against the original 4DGS, without the edit residual or gate.
    g._deformation.deformation_net.use_mard = False
    g.spatial_lr_scale = gaussians.spatial_lr_scale
    g._deformation.eval()
    for p in g._deformation.parameters():
        p.requires_grad_(False)
    for _attr in ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity"):
        if hasattr(g, _attr):
            getattr(g, _attr).requires_grad_(False)
    return g


def base_iteration(opt, checkpoint_int):
    """Resolve the frozen reference iteration."""
    ei = int(getattr(opt, "eagr_base_iteration", -1))
    if ei >= 0:
        return ei
    return checkpoint_int


def base_iteration_suffix(opt):
    return str(getattr(opt, "eagr_base_iteration_suffix", "") or "")


def indices_at_time(train_dataset, t, eps=5e-4):
    """Return training samples aligned with time t."""
    it = getattr(train_dataset, "image_times", None)
    if it is None:
        # PanopticSports stores dictionaries with camera, time, and image.
        if len(train_dataset) > 0 and isinstance(train_dataset[0], dict):
            tf = float(t)
            return [
                i
                for i, item in enumerate(train_dataset)
                if "time" in item and abs(float(item["time"]) - tf) < eps
            ]
        return list(range(len(train_dataset)))
    out = []
    tf = float(t)
    for i in range(len(train_dataset)):
        if abs(float(it[i]) - tf) < eps:
            out.append(i)
    return out


def _camera_world_view_numpy(cam):
    """Return a 4x4 world-view matrix for either supported camera type."""
    if isinstance(cam, dict):
        mat = cam["camera"].viewmatrix
    else:
        mat = cam.world_view_transform
    if torch.is_tensor(mat):
        mat = mat.detach().cpu().numpy()
    mat = np.asarray(mat, dtype=np.float64)
    if mat.ndim == 3 and mat.shape[0] == 1:
        mat = mat[0]
    return mat


def _pose_max_diff(cam_a, cam_b):
    Wa = _camera_world_view_numpy(cam_a)
    Wb = _camera_world_view_numpy(cam_b)
    return float(np.abs(Wa - Wb).max())


def _pose_max_diff_rt(R, T, cam_b, pose_eps_internal=None):
    """Compare an (R, T) pair with a camera."""
    Ra = np.asarray(R, dtype=np.float64)
    Ta = np.asarray(T, dtype=np.float64).ravel()
    Rb, Tb = cam_b.R, cam_b.T
    if torch.is_tensor(Rb):
        Rb = Rb.detach().cpu().numpy()
    if torch.is_tensor(Tb):
        Tb = Tb.detach().cpu().numpy()
    Rb = np.asarray(Rb, dtype=np.float64)
    Tb = np.asarray(Tb, dtype=np.float64).ravel()
    return max(float(np.abs(Ra - Rb).max()), float(np.abs(Ta - Tb).max()))


def exclude_edit_pose(train_ds_wrapper, pool, edit_pose_cam, pose_eps=0.02):
    """Exclude the supervised camera pose from EAGR replay views."""
    if edit_pose_cam is None:
        return pool
    raw_ds = getattr(train_ds_wrapper, "dataset", None)
    poses = getattr(raw_ds, "image_poses", None) if raw_ds is not None else None
    out = []
    if poses is not None:
        for idx in pool:
            R, T = poses[idx]
            if _pose_max_diff_rt(R, T, edit_pose_cam) > pose_eps:
                out.append(idx)
    else:
        for idx in pool:
            c = train_ds_wrapper[idx]
            if _pose_max_diff(c, edit_pose_cam) > pose_eps:
                out.append(idx)
    return out


def camera_path_filters(opt):
    """Parse the optional camera-path filter for EAGR replay views."""
    v = getattr(opt, "eagr_train_cam_path_substrings", None)
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        out = [str(x).strip() for x in v if str(x).strip()]
        return out if out else None
    s = str(v).strip()
    if not s:
        return None
    return [x.strip() for x in s.split(",") if x.strip()]


def filter_by_path(train_ds_wrapper, pool, substrings):
    """Filter replay samples by camera-path substrings."""
    if not substrings:
        return pool
    raw = getattr(train_ds_wrapper, "dataset", None)
    paths = getattr(raw, "image_paths", None) if raw is not None else None
    if paths is None or len(paths) == 0:
        return pool
    out = []
    for idx in pool:
        if idx < 0 or idx >= len(paths):
            continue
        p = str(paths[idx])
        if any(sub in p for sub in substrings):
            out.append(idx)
    return out


def nearest_edited_camera(edited_cameras, t):
    if not edited_cameras:
        return None
    tf = float(t)
    return min(edited_cameras, key=lambda c: abs(float(c.time) - tf))


def reproject_stability(stability, edit_camera, rcam, depth_view):
    """
    Reproject the supervised-view gate into an EAGR replay view.

    Invalid projections retain full stable-region protection.
    """
    import math

    device = depth_view.device
    dtype = depth_view.dtype
    H, W = depth_view.shape
    depth_u = depth_view.detach().clamp(min=0.0)

    if isinstance(rcam, dict):
        raster_cam = rcam["camera"]
        tan_x = float(raster_cam.tanfovx)
        tan_y = float(raster_cam.tanfovy)
        w2c = raster_cam.viewmatrix
        if w2c.ndim == 3 and w2c.shape[0] == 1:
            w2c = w2c[0]
    else:
        FoVx = float(rcam.FoVx)
        FoVy = float(rcam.FoVy)
        tan_x = math.tan(FoVx * 0.5)
        tan_y = math.tan(FoVy * 0.5)
        w2c = rcam.world_view_transform
    jj, ii = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij",
    )
    # Inverse of the rasterizer's NDC-to-pixel convention.
    ndc_x = (2.0 * (ii + 0.5) + 1.0) / float(W) - 1.0
    ndc_y = (2.0 * (jj + 0.5) + 1.0) / float(H) - 1.0
    z = depth_u.clamp(min=1e-6)
    x_cam = ndc_x * tan_x * z
    y_cam = ndc_y * tan_y * z
    z_cam = z
    p_view_h = torch.stack([x_cam, y_cam, z_cam, torch.ones_like(z_cam)], dim=-1).reshape(-1, 4)
    w2c = w2c.to(device=device, dtype=dtype)
    inv_w2c = torch.inverse(w2c)
    p_world_h = p_view_h @ inv_w2c
    p_world = p_world_h[:, :3].reshape(H, W, 3)

    p_wh = torch.cat(
        [p_world.reshape(-1, 3), torch.ones(H * W, 1, device=device, dtype=dtype)], dim=1
    )
    edit_projection = edit_camera.full_proj_transform.to(device=device, dtype=dtype)
    edit_clip = p_wh @ edit_projection
    wclip = edit_clip[:, 3:4].clamp(min=1e-8)
    edit_ndc = edit_clip[:, :3] / wclip
    gx = edit_ndc[:, 0].reshape(H, W)
    gy = edit_ndc[:, 1].reshape(H, W)

    gate_in = stability.detach().unsqueeze(0).unsqueeze(0)
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    sampled = F.grid_sample(
        gate_in,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    gate_w = sampled.squeeze(0).squeeze(0)

    valid = (
        (edit_clip[:, 3] > 1e-6)
        & (gx.reshape(-1).abs() <= 1.0 + 0.05)
        & (gy.reshape(-1).abs() <= 1.0 + 0.05)
    ).reshape(H, W)
    valid = valid & (depth_u > 1e-6)
    gate_w = torch.where(valid, gate_w, torch.ones_like(gate_w))
    return gate_w


def _minicam_dynerf_train(raw_ds, idx, znear=0.01, zfar=100.0):
    """Build a DyNeRF MiniCam without loading the RGB frame."""
    from scene.cameras import MiniCam
    from utils.graphics_utils import focal2fov, getProjectionMatrix, getWorld2View2

    W, H = raw_ds.img_wh
    focal = raw_ds.focal[0]
    FoVx = focal2fov(focal, W)
    FoVy = focal2fov(focal, H)
    R, T = raw_ds.image_poses[idx]
    R = np.asarray(R, dtype=np.float32)
    T = np.asarray(T, dtype=np.float32).reshape(3)
    world_view_transform = torch.tensor(
        getWorld2View2(R, T, np.zeros(3, dtype=np.float32), 1.0), dtype=torch.float32
    ).transpose(0, 1)
    proj = getProjectionMatrix(znear=znear, zfar=zfar, fovX=FoVx, fovY=FoVy).transpose(0, 1)
    full_proj = (world_view_transform.unsqueeze(0).bmm(proj.unsqueeze(0))).squeeze(0)
    t = float(raw_ds.image_times[idx])
    return MiniCam(W, H, FoVy, FoVx, znear, zfar, world_view_transform, full_proj, t)


def prepare_depth_cache(
    scene,
    gaussians_base,
    pipe,
    background,
    opt,
    edited_cameras,
    cache_ckpt_int,
    model_path,
    eagr_train_ds,
):
    """Prepare frozen-reference depths and replay cameras for EAGR."""
    from scene.neural_3D_dataset_NDC import Neural3D_NDC_Dataset

    empty = {"eagr_minicams": None, "base_depth_train_cpu": None, "base_depth_edited_cpu": None}
    use_cache = getattr(opt, "eagr_use_base_depth_cache", None)
    if use_cache is None:
        use_cache = getattr(opt, "use_base_depth_cache", True)
    if not use_cache:
        return empty
    raw_ds = getattr(eagr_train_ds, "dataset", None)
    if raw_ds is None or not isinstance(raw_ds, Neural3D_NDC_Dataset):
        print("[EAGR] Dataset is not DyNeRF; using online reference rendering.")
        return empty

    n_train = len(eagr_train_ds)
    cache_path = os.path.join(model_path, f"eagr_base_depth_ckpt{cache_ckpt_int}.pt")
    eagr_minicams = [
        _minicam_dynerf_train(raw_ds, i)
        for i in tqdm(range(n_train), desc="[EAGR] Building replay cameras")
    ]

    load_path = cache_path
    if os.path.isfile(load_path):
        try:
            blob = torch.load(load_path, map_location="cpu", weights_only=True)
            if blob.get("n_train") == n_train and int(blob.get("ckpt", -1)) == int(cache_ckpt_int):
                train_depths = blob["train_depths"]
                edited_restored = {}
                for ks, v in blob["edited_depths"].items():
                    uid_s, t_s = ks.split("|", 1)
                    edited_restored[(int(uid_s), float(t_s))] = v
                print(f"[EAGR] Loaded reference-depth cache: {load_path}")
                return {
                    "eagr_minicams": eagr_minicams,
                    "base_depth_train_cpu": train_depths,
                    "base_depth_edited_cpu": edited_restored,
                }
        except Exception as e:
            print(f"[EAGR] Cache load failed; rebuilding: {e}")

    train_depths = []
    for i in tqdm(range(n_train), desc="[EAGR] Rendering replay depths"):
        mc = eagr_minicams[i]
        with torch.no_grad():
            d = (
                render(
                    mc,
                    gaussians_base,
                    pipe,
                    background,
                    stage="fine",
                    cam_type=scene.dataset_type,
                )["depth"]
                .squeeze()
                .float()
                .cpu()
            )
        train_depths.append(d)

    edited_depths = {}
    edited_save = {}
    for cam in tqdm(edited_cameras, desc="[EAGR] Rendering edit-view depths"):
        k = (cam.uid, round(float(cam.time), 5))
        with torch.no_grad():
            d = (
                render(
                    cam,
                    gaussians_base,
                    pipe,
                    background,
                    stage="fine",
                    cam_type=None if scene.dataset_type == "PanopticSports" else scene.dataset_type,
                )["depth"]
                .squeeze()
                .float()
                .cpu()
            )
        edited_depths[k] = d
        edited_save[f"{k[0]}|{k[1]:.5f}"] = d

    try:
        torch.save(
            {
                "ckpt": int(cache_ckpt_int),
                "n_train": n_train,
                "train_depths": train_depths,
                "edited_depths": edited_save,
            },
            cache_path,
        )
        print(f"[EAGR] Wrote reference-depth cache: {cache_path}")
    except Exception as e:
        print(f"[EAGR] Cache write failed; continuing without it: {e}")

    return {
        "eagr_minicams": eagr_minicams,
        "base_depth_train_cpu": train_depths,
        "base_depth_edited_cpu": edited_depths,
    }
