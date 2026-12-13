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
import sys
import numpy as np
import random
import os
import torch
import torch.nn.functional as F
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
from torch.utils.data import DataLoader
from utils.timer import Timer
from utils.loader_utils import FineSampler, get_stamp_list
from utils.scene_utils import render_training_image
import copy
from scene import eagr
from utils.params_utils import merge_hparams

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def scene_reconstruction(
    dataset,
    opt,
    hyper,
    pipe,
    testing_iterations,
    saving_iterations,
    checkpoint_iterations,
    checkpoint,
    debug_from,
    gaussians,
    scene,
    stage,
    tb_writer,
    train_iter,
    timer,
):
    first_iter = 0

    gaussians.training_setup(opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_psnr_for_log = 0.0

    final_iter = train_iter
    first_iter += 1

    video_cams = scene.getVideoCameras()
    test_cams = scene.getTestCameras()
    train_cams = scene.getTrainCameras()

    if not viewpoint_stack and not opt.dataloader:
        # dnerf's branch
        viewpoint_stack = [i for i in train_cams]
        temp_list = copy.deepcopy(viewpoint_stack)

    batch_size = opt.batch_size
    print("data loading done")
    if opt.dataloader:
        viewpoint_stack = scene.getTrainCameras()
        if opt.custom_sampler is not None:
            sampler = FineSampler(viewpoint_stack)
            viewpoint_stack_loader = DataLoader(
                viewpoint_stack,
                batch_size=batch_size,
                sampler=sampler,
                num_workers=0,
                collate_fn=list,
            )
            random_loader = False
        else:
            viewpoint_stack_loader = DataLoader(
                viewpoint_stack, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=list
            )
            random_loader = True
        loader = iter(viewpoint_stack_loader)

    # dynerf, zerostamp_init

    if stage == "coarse" and opt.zerostamp_init:
        load_in_memory = True
        # batch_size = 4
        temp_list = get_stamp_list(viewpoint_stack, 0)
        viewpoint_stack = temp_list.copy()
    else:
        load_in_memory = False

    if checkpoint:
        first_iter = int(checkpoint) + 1
    count = 0
    print(
        f"stage={stage}, first_iter={first_iter}, final_iter={final_iter}, train_iter={train_iter}"
    )
    progress_bar = tqdm(range(first_iter, final_iter), desc="Training progress")

    for iteration in range(first_iter, final_iter + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                (
                    custom_cam,
                    do_training,
                    pipe.convert_SHs_python,
                    pipe.compute_cov3D_python,
                    keep_alive,
                    scaling_modifer,
                ) = network_gui.receive()
                if custom_cam != None:
                    count += 1
                    viewpoint_index = (count) % len(video_cams)
                    if (count // (len(video_cams))) % 2 == 0:
                        viewpoint_index = viewpoint_index
                    else:
                        viewpoint_index = len(video_cams) - viewpoint_index - 1

                    viewpoint = video_cams[viewpoint_index]
                    custom_cam.time = viewpoint.time

                    net_image = render(
                        custom_cam,
                        gaussians,
                        pipe,
                        background,
                        scaling_modifer,
                        stage=stage,
                        cam_type=scene.dataset_type,
                    )["render"]
                    net_image_bytes = memoryview(
                        (torch.clamp(net_image, min=0, max=1.0) * 255)
                        .byte()
                        .permute(1, 2, 0)
                        .contiguous()
                        .cpu()
                        .numpy()
                    )
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                print(e)
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera

        # dynerf's branch
        if opt.dataloader and not load_in_memory:
            try:
                viewpoint_cams = next(loader)
            except StopIteration:
                print("reset dataloader into random dataloader.")
                if not random_loader:
                    viewpoint_stack_loader = DataLoader(
                        viewpoint_stack,
                        batch_size=opt.batch_size,
                        shuffle=True,
                        num_workers=0,
                        collate_fn=list,
                    )
                    random_loader = True
                loader = iter(viewpoint_stack_loader)
        else:
            idx = 0
            viewpoint_cams = []
            while idx < batch_size:
                viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
                if not viewpoint_stack:
                    viewpoint_stack = temp_list.copy()
                viewpoint_cams.append(viewpoint_cam)
                idx += 1
            if len(viewpoint_cams) == 0:
                continue

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True
        images = []
        gt_images = []
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        for viewpoint_cam in viewpoint_cams:
            now_stage = stage
            render_pkg = render(
                viewpoint_cam,
                gaussians,
                pipe,
                background,
                stage=now_stage,
                cam_type=scene.dataset_type,
            )
            image, viewspace_point_tensor, visibility_filter, radii = (
                render_pkg["render"],
                render_pkg["viewspace_points"],
                render_pkg["visibility_filter"],
                render_pkg["radii"],
            )
            images.append(image.unsqueeze(0))
            if scene.dataset_type != "PanopticSports":
                gt_image = viewpoint_cam.original_image.cuda()
            else:
                gt_image = viewpoint_cam["image"].cuda()

            gt_images.append(gt_image.unsqueeze(0))
            radii_list.append(radii.unsqueeze(0))
            visibility_filter_list.append(visibility_filter.unsqueeze(0))
            viewspace_point_tensor_list.append(viewspace_point_tensor)

        radii = torch.cat(radii_list, 0).max(dim=0).values
        visibility_filter = torch.cat(visibility_filter_list).any(dim=0)
        image_tensor = torch.cat(images, 0)
        gt_image_tensor = torch.cat(gt_images, 0)
        # Loss
        Ll1 = l1_loss(image_tensor, gt_image_tensor[:, :3, :, :])

        psnr_ = psnr(image_tensor, gt_image_tensor).mean().double()
        # norm

        loss = Ll1
        if stage == "fine" and hyper.time_smoothness_weight != 0:
            # tv_loss = 0
            tv_loss = gaussians.compute_regulation(
                hyper.time_smoothness_weight, hyper.l1_time_planes, hyper.plane_tv_weight
            )
            loss += tv_loss
        if opt.lambda_dssim != 0:
            ssim_loss = ssim(image_tensor, gt_image_tensor)
            loss += opt.lambda_dssim * (1.0 - ssim_loss)

        loss.backward()
        if not torch.isfinite(loss).all():
            print(f"[Warning] Non-finite loss at iteration {iteration}; skipping update.")
            gaussians.optimizer.zero_grad(set_to_none=True)
            iter_end.record()
            continue
        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor)
        for idx in range(0, len(viewspace_point_tensor_list)):
            viewspace_point_tensor_grad = (
                viewspace_point_tensor_grad + viewspace_point_tensor_list[idx].grad
            )
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_psnr_for_log = 0.4 * psnr_ + 0.6 * ema_psnr_for_log
            total_point = gaussians._xyz.shape[0]
            if iteration % 10 == 0:
                progress_bar.set_postfix(
                    {
                        "Loss": f"{ema_loss_for_log:.{7}f}",
                        "psnr": f"{psnr_:.{2}f}",
                        "point": f"{total_point}",
                    }
                )
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            timer.pause()
            training_report(
                tb_writer,
                iteration,
                Ll1,
                loss,
                l1_loss,
                iter_start.elapsed_time(iter_end),
                testing_iterations,
                scene,
                render,
                [pipe, background],
                "fine",
                scene.dataset_type,
            )
            if iteration in saving_iterations:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration, stage)
            if dataset.render_process:
                if (
                    (iteration < 1000 and iteration % 10 == 9)
                    or (iteration < 3000 and iteration % 50 == 49)
                    or (iteration < 60000 and iteration % 100 == 99)
                ):
                    render_training_image(
                        scene,
                        gaussians,
                        [test_cams[iteration % len(test_cams)]],
                        render,
                        pipe,
                        background,
                        stage + "test",
                        iteration,
                        timer.get_elapsed_time(),
                        scene.dataset_type,
                    )
                    render_training_image(
                        scene,
                        gaussians,
                        [train_cams[iteration % len(train_cams)]],
                        render,
                        pipe,
                        background,
                        stage + "train",
                        iteration,
                        timer.get_elapsed_time(),
                        scene.dataset_type,
                    )

            timer.start()
            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
                )
                gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)

                if stage == "coarse":
                    opacity_threshold = opt.opacity_threshold_coarse
                    densify_threshold = opt.densify_grad_threshold_coarse
                elif stage == "fine":
                    opacity_threshold = opt.opacity_threshold_fine_init - iteration * (
                        opt.opacity_threshold_fine_init - opt.opacity_threshold_fine_after
                    ) / (opt.densify_until_iter)
                    densify_threshold = opt.densify_grad_threshold_fine_init - iteration * (
                        opt.densify_grad_threshold_fine_init - opt.densify_grad_threshold_after
                    ) / (opt.densify_until_iter)
                else:
                    opacity_threshold = opt.opacity_threshold_fine_after
                    densify_threshold = opt.densify_grad_threshold_after

                if (
                    iteration > opt.densify_from_iter
                    and iteration % opt.densification_interval == 0
                    and gaussians.get_xyz.shape[0] < 360000
                ):
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify(
                        densify_threshold,
                        opacity_threshold,
                        scene.cameras_extent,
                        size_threshold,
                        5,
                        5,
                        scene.model_path,
                        iteration,
                        stage,
                    )

                if (
                    iteration > opt.pruning_from_iter
                    and iteration % opt.pruning_interval == 0
                    and gaussians.get_xyz.shape[0] > 200000
                ):
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.prune(
                        densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold
                    )

                if (
                    iteration % opt.densification_interval == 0
                    and gaussians.get_xyz.shape[0] < 360000
                    and opt.add_point
                ):
                    gaussians.grow(5, 5, scene.model_path, iteration, stage)
                if iteration % opt.opacity_reset_interval == 0:
                    print("reset opacity")
                    gaussians.reset_opacity()

            # Optimizer step
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)

            if iteration in checkpoint_iterations:
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save(
                    (gaussians.capture(), iteration),
                    scene.model_path + "/chkpnt" + f"_{stage}_" + str(iteration) + ".pth",
                )


def load_edited_images_and_train(
    dataset,
    hyper,
    opt,
    pipe,
    testing_iterations,
    saving_iterations,
    checkpoint_iterations,
    checkpoint,
    debug_from,
    expname,
    edited_images_dir=None,
    save_suffix="",
    no_freeze_stage2=False,
    stage2_no_densify=False,
):
    """Optimize a pretrained 4DGS from a supervised edited-view video."""
    print("=" * 80)
    print("Loading edited frames and optimizing 4D Gaussians")
    print("=" * 80)

    import json
    from PIL import Image
    from torchvision import transforms

    tb_writer = None
    gaussians = GaussianModel(dataset.sh_degree, hyper)
    timer = Timer()
    timer.start()

    # The editable checkpoint and optimizer counter can be selected separately.
    checkpoint_int = int(checkpoint) if checkpoint else None
    _li = int(getattr(opt, "load_scene_iteration", -1))
    _scene_suf = str(getattr(opt, "load_scene_iteration_suffix", "") or "")
    if _li >= 0:
        scene_load_iter = _li
        scene_load_suffix = _scene_suf
    else:
        scene_load_iter = checkpoint_int
        scene_load_suffix = _scene_suf
    print(
        f"\nLoading pretrained scene: iteration_{scene_load_iter}"
        f"{scene_load_suffix} (counter={checkpoint_int})"
    )
    print(f"Model path: {dataset.model_path}")
    print(f"Source path: {dataset.source_path}")
    source_markers = (
        "sparse",
        "transforms_train.json",
        "poses_bounds.npy",
        "dataset.json",
        "train_meta.json",
        "points3D_multipleview.ply",
    )
    has_supported_source = bool(dataset.source_path) and any(
        os.path.exists(os.path.join(dataset.source_path, marker)) for marker in source_markers
    )
    if not has_supported_source:
        raise FileNotFoundError(
            f"The source scene is missing or has an unsupported layout: {dataset.source_path}"
        )
    scene = Scene(
        dataset,
        gaussians,
        load_iteration=scene_load_iter,
        load_iteration_suffix=scene_load_suffix,
    )

    _eagr_cache_ckpt = None
    gaussians_base = None
    if opt.use_eagr or opt.use_eagr_motion_transfer:
        if checkpoint_int is None:
            raise ValueError("EAGR requires --start_checkpoint.")
        else:
            _eagr_bi = eagr.base_iteration(opt, checkpoint_int)
            _eagr_bsuf = eagr.base_iteration_suffix(opt)
            _eagr_cache_ckpt = _eagr_bi
            gaussians_base = eagr.build_frozen_base(gaussians, dataset, hyper, _eagr_bi, _eagr_bsuf)
            print(
                "[EAGR] Loaded frozen reference 4DGS from "
                f"point_cloud/iteration_{_eagr_bi}{_eagr_bsuf}."
            )

    print("\n" + "=" * 80)
    print("Loading edited supervision frames")
    print("=" * 80)

    if edited_images_dir is None:
        edited_images_dir = os.path.join(dataset.model_path, "edited_images")

    # Accept either the frame directory or its parent.
    metadata_file = os.path.join(edited_images_dir, "edited_images_metadata.json")
    if not os.path.exists(metadata_file):
        metadata_file = os.path.join(
            os.path.dirname(edited_images_dir), "edited_images_metadata.json"
        )

    if not os.path.exists(metadata_file):
        metadata_file = os.path.join(
            os.path.dirname(os.path.dirname(edited_images_dir)), "edited_images_metadata.json"
        )

    if not os.path.exists(metadata_file):
        raise FileNotFoundError(
            f"Could not locate edited_images_metadata.json near {edited_images_dir}."
        )

    print(f"Loading metadata: {metadata_file}")
    with open(metadata_file, "r") as f:
        metadata = json.load(f)

    # Reconstruct the supervised cameras directly from metadata.
    from scene.cameras import Camera

    edited_dataset = {}  # {uid: edited_image_tensor}
    edited_cameras = []
    to_tensor = transforms.ToTensor()

    # Match the edited frames to the source dataset resolution.
    target_width = None
    target_height = None
    train_cams = scene.getTrainCameras()
    if len(train_cams) > 0:
        sample_cam = train_cams[0]
        if isinstance(sample_cam, dict):
            sample_image = sample_cam["image"]
            target_height = int(sample_image.shape[-2])
            target_width = int(sample_image.shape[-1])
        else:
            target_width = sample_cam.image_width
            target_height = sample_cam.image_height
        print(f"Target resolution: {target_width}x{target_height}")
    else:
        target_width = 1280
        target_height = 720
        print(f"Using fallback resolution: {target_width}x{target_height}")

    print(f"Loading {len(metadata['cameras'])} edited frames.")

    for cam_meta in tqdm(metadata["cameras"]):
        uid = cam_meta["uid"]
        image_path = cam_meta["image_path"]

        if not os.path.isabs(image_path):
            image_path = os.path.join(os.path.dirname(metadata_file), image_path)

        if not os.path.exists(image_path):
            print(f"Warning: edited frame does not exist: {image_path}")
            continue

        edited_img = Image.open(image_path).convert("RGB")
        if edited_img.size[0] != target_width or edited_img.size[1] != target_height:
            edited_img = edited_img.resize((target_width, target_height), Image.LANCZOS)
        edited_img_tensor = to_tensor(edited_img)

        R = np.array(cam_meta["R"], dtype=np.float32)
        T = np.array(cam_meta["T"], dtype=np.float32)
        FoVx = cam_meta.get("FoVx")
        FoVy = cam_meta.get("FoVy")
        trans = np.array(cam_meta.get("trans", [0.0, 0.0, 0.0]), dtype=np.float32)
        scale = cam_meta.get("scale", 1.0)
        fid_value = cam_meta.get("fid", 0.0)

        # Reuse source intrinsics if metadata omits either field of view.
        if FoVx is None or FoVy is None:
            train_cams = scene.getTrainCameras()
            if len(train_cams) > 0:
                sample_cam = train_cams[0]
                if isinstance(sample_cam, dict):
                    raster_cam = sample_cam["camera"]
                    sample_fovx = 2.0 * np.arctan(float(raster_cam.tanfovx))
                    sample_fovy = 2.0 * np.arctan(float(raster_cam.tanfovy))
                else:
                    sample_fovx = float(sample_cam.FoVx)
                    sample_fovy = float(sample_cam.FoVy)
                FoVx = sample_fovx if FoVx is None else FoVx
                FoVy = sample_fovy if FoVy is None else FoVy
            else:
                FoVx = FoVx if FoVx is not None else np.deg2rad(60.0)
                FoVy = FoVy if FoVy is not None else np.deg2rad(60.0)

        if edited_img_tensor.shape[0] == 3:
            edited_img_tensor = torch.cat(
                [
                    edited_img_tensor,
                    torch.ones(
                        (1, edited_img_tensor.shape[1], edited_img_tensor.shape[2]),
                        device=edited_img_tensor.device,
                    ),
                ],
                dim=0,
            )

        reconstructed_cam = Camera(
            colmap_id=cam_meta.get("colmap_id", 0),
            R=R,
            T=T,
            FoVx=FoVx,
            FoVy=FoVy,
            image=edited_img_tensor,
            gt_alpha_mask=None,
            image_name=cam_meta.get("image_name", uid),
            uid=uid,
            trans=trans,
            scale=scale,
            data_device="cuda",
            time=fid_value,
            depth=None,
        )

        if hasattr(reconstructed_cam, "fid"):
            reconstructed_cam.fid = torch.tensor([fid_value], device="cuda")
        elif hasattr(reconstructed_cam, "time"):
            reconstructed_cam.time = fid_value

        edited_cameras.append(reconstructed_cam)
        edited_dataset[uid] = edited_img_tensor[:3, :, :].cpu()

    if not edited_cameras:
        raise ValueError("No edited frames found. Check image_path in edited_images_metadata.json.")
    print(f"Loaded {len(edited_dataset)} edited frames.")

    # Edited PanopticSports supervision uses the standard Camera rasterizer.
    edited_cam_type = None if scene.dataset_type == "PanopticSports" else scene.dataset_type

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    checkpoint_int = int(checkpoint) if checkpoint else None
    first_iter = checkpoint_int + 1 if checkpoint_int else 1
    final_iter = checkpoint_int + opt.edit_iterations if checkpoint_int else opt.edit_iterations

    # Stage 1 uses only the first edited frame.
    first_frame_cameras = [cam for cam in edited_cameras if abs(cam.time - 0.0) < 1e-6]
    if not first_frame_cameras:
        first_frame_cameras = [min(edited_cameras, key=lambda c: c.time)]

    eagr_train_ds = scene.getTrainCameras()
    eagr_edit_pose_cam = edited_cameras[0] if edited_cameras else None
    eagr_ctx = {"eagr_minicams": None, "base_depth_train_cpu": None, "base_depth_edited_cpu": None}
    if gaussians_base is not None:
        eagr_ctx = eagr.prepare_depth_cache(
            scene,
            gaussians_base,
            pipe,
            background,
            opt,
            edited_cameras,
            _eagr_cache_ckpt,
            dataset.model_path,
            eagr_train_ds,
        )
        print(
            f"[EAGR] gamma={float(getattr(opt, 'eagr_gamma', 10.0))} "
            f"lambda_s1={float(getattr(opt, 'lambda_eagr_stage1', 0.05))} "
            f"lambda_s2={float(getattr(opt, 'lambda_eagr_stage2', 0.01))} "
            f"gate_down={int(getattr(opt, 'eagr_gate_downscale', 1))} "
            f"base_cache={'on' if eagr_ctx.get('base_depth_train_cpu') is not None else 'off'}"
        )
        _subs = eagr.camera_path_filters(opt)
        if _subs:
            print(f"[EAGR] Replay camera-path filter: {_subs}")

    stage1_end_iter = getattr(opt, "stage1_iterations", 0)
    # The paper uses a fixed transition at iteration 17,000.
    # Starting from that checkpoint runs only Dynamic Rewriting.
    stages = []
    if first_iter <= stage1_end_iter:
        stages.append(
            {
                "name": "Stage 1: Static Adaptation",
                "start": first_iter,
                "end": min(stage1_end_iter, final_iter),
                "first_frame_only": True,
                "use_densification": True,
            }
        )
    if stage1_end_iter < final_iter:
        stages.append(
            {
                "name": "Stage 2: Dynamic Rewriting",
                "start": max(first_iter, stage1_end_iter + 1),
                "end": final_iter,
                "first_frame_only": False,
                "use_densification": not stage2_no_densify,
            }
        )

    output_suffix = str(save_suffix or "")
    output_dir = os.path.join(
        scene.model_path,
        "point_cloud",
        f"iteration_{final_iter}{output_suffix}",
    )
    if os.path.isdir(output_dir):
        print(
            f"\nTraining skipped because {output_dir} already exists. "
            "Choose a different --save_suffix to create another run."
        )
        return

    all_cameras_loader = DataLoader(
        edited_cameras, batch_size=opt.batch_size, shuffle=True, num_workers=0, collate_fn=list
    )
    first_frame_loader = DataLoader(
        first_frame_cameras, batch_size=opt.batch_size, shuffle=True, num_workers=0, collate_fn=list
    )

    use_eagr_motion_transfer = bool(getattr(opt, "use_eagr_motion_transfer", False))
    eagr_motion_transfer_mode = (
        str(getattr(opt, "eagr_motion_transfer_mode", "rigid")).strip().lower()
    )
    if eagr_motion_transfer_mode != "rigid":
        raise ValueError("The final Act4D release supports only rigid EAGR transfer.")

    eagr_motion_transfer_cache = None
    if use_eagr_motion_transfer:
        if gaussians_base is None:
            raise RuntimeError("EAGR motion transfer requires the frozen base 4DGS.")
        eagr_motion_transfer_cache = eagr.EAGRTransferMatcher(
            k=int(getattr(opt, "eagr_motion_transfer_k", 4)),
            candidate_k=int(getattr(opt, "eagr_motion_transfer_candidate_k", 12)),
            samples=int(getattr(opt, "eagr_motion_transfer_samples", 3)),
            rebuild_interval=int(
                getattr(
                    opt,
                    "eagr_motion_transfer_rebuild_interval",
                    1000,
                )
            ),
            rebuild_growth=float(getattr(opt, "eagr_motion_transfer_rebuild_growth", 0.05)),
            dynamic_quantile=float(
                getattr(
                    opt,
                    "eagr_motion_transfer_dynamic_quantile",
                    0.65,
                )
            ),
        )
        print(
            "[EAGR] motion transfer enabled: "
            f"mode={eagr_motion_transfer_mode}, "
            f"k={eagr_motion_transfer_cache.k}, "
            f"candidate_k={eagr_motion_transfer_cache.candidate_k}, "
            f"samples={eagr_motion_transfer_cache.samples}, "
            f"lambda={float(getattr(opt, 'lambda_eagr_motion_transfer', 0.0))}, "
            f"fit_confidence="
            f"{bool(getattr(opt, 'eagr_motion_transfer_use_fit_confidence', True))}"
        )

    for stage_idx, stage_info in enumerate(stages):
        stage_start = stage_info["start"]
        stage_end = stage_info["end"]
        stage_first_frame_only = stage_info["first_frame_only"]
        stage_use_densify = stage_info["use_densification"]
        stage_use_deform_reg = not stage_first_frame_only
        freeze_original = not stage_first_frame_only and not no_freeze_stage2
        gaussians._deformation.deformation_net.use_mard = (
            hyper.use_mard and not stage_first_frame_only
        )

        print("\n" + "=" * 80)
        print(f"{stage_info['name']}  (iter {stage_start} -> {stage_end})")
        frame_desc = (
            "first frame" if stage_first_frame_only else f"all {len(edited_cameras)} frames"
        )
        print(f"  Supervision: {frame_desc}")
        print(f"  Densification: {'on' if stage_use_densify else 'off'}")
        print(f"  Freeze original Gaussians: {'yes' if freeze_original else 'no'}")
        print(f"  Deformation regularization: {'on' if stage_use_deform_reg else 'off'}")
        print(f"  Gaussian count: {gaussians.get_xyz.shape[0]}")
        print(
            f"  LR steps: 1->{stage_end - stage_start + 1} (max_steps={opt.position_lr_max_steps})"
        )
        lambda_stable = opt.lambda_eagr_stage1 if stage_first_frame_only else opt.lambda_eagr_stage2
        if opt.use_eagr and gaussians_base is not None:
            print(
                f"  EAGR: {'on' if lambda_stable > 0 else 'off'} "
                f"(lambda_eagr={lambda_stable}, stage_idx={stage_idx})"
            )
        print(
            f"  EAGR motion transfer ({eagr_motion_transfer_mode}): "
            f"{'on' if use_eagr_motion_transfer and not stage_first_frame_only else 'off'}"
        )
        print("=" * 80)

        gaussians.training_setup(
            opt,
            freeze_static=freeze_original,
            freeze_deformation=stage_first_frame_only,
            freeze_original_only=freeze_original,
        )

        ema_loss_for_log = 0.0
        ema_psnr_for_log = 0.0
        progress_bar = tqdm(range(stage_start, stage_end + 1), desc=stage_info["name"])

        if stage_first_frame_only:
            loader = iter(first_frame_loader)
            current_loader_ref = first_frame_loader
        else:
            loader = iter(all_cameras_loader)
            current_loader_ref = all_cameras_loader

        stage_total_iters = stage_end - stage_start + 1
        for iteration in range(stage_start, stage_end + 1):
            iter_start.record()

            relative_iter = iteration - stage_start + 1
            gaussians.update_learning_rate(relative_iter)

            if iteration % 1000 == 0:
                gaussians.oneupSHdegree()

            try:
                viewpoint_cams = next(loader)
            except StopIteration:
                loader = iter(current_loader_ref)
                viewpoint_cams = next(loader)

            images = []
            gt_images = []
            radii_list = []
            visibility_filter_list = []
            viewspace_point_tensor_list = []

            _main_render_depth = None
            _main_render_time = None
            for viewpoint_cam in viewpoint_cams:
                render_pkg = render(
                    viewpoint_cam,
                    gaussians,
                    pipe,
                    background,
                    stage="fine",
                    cam_type=edited_cam_type,
                )
                image, viewspace_point_tensor, visibility_filter, radii = (
                    render_pkg["render"],
                    render_pkg["viewspace_points"],
                    render_pkg["visibility_filter"],
                    render_pkg["radii"],
                )
                images.append(image.unsqueeze(0))

                gt_image = (
                    edited_dataset[viewpoint_cam.uid].cuda()
                    if viewpoint_cam.uid in edited_dataset
                    else None
                )
                if gt_image is None:
                    gt_image = viewpoint_cam.original_image[:3, :, :].cuda()
                gt_images.append(gt_image.unsqueeze(0))

                radii_list.append(radii.unsqueeze(0))
                visibility_filter_list.append(visibility_filter.unsqueeze(0))
                viewspace_point_tensor_list.append(viewspace_point_tensor)
            if len(viewpoint_cams) == 1:
                _main_render_depth = render_pkg["depth"]
                _main_render_time = float(viewpoint_cams[0].time)

            radii = torch.cat(radii_list, 0).max(dim=0).values
            visibility_filter = torch.cat(visibility_filter_list).any(dim=0)
            image_tensor = torch.cat(images, 0)
            gt_image_tensor = torch.cat(gt_images, 0)

            Ll1 = l1_loss(image_tensor, gt_image_tensor[:, :3, :, :])
            psnr_ = psnr(image_tensor, gt_image_tensor).mean().double()

            loss = Ll1
            eagr_motion_score = None
            eagr_transfer_loss = torch.zeros((), device=loss.device)
            eagr_transfer_weighted_loss = torch.zeros((), device=loss.device)
            eagr_support_scores = None
            eagr_transfer_ramp = 0.0
            eagr_transfer_loss_step = False
            eagr_transfer_stats = {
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
                "rebuilt": False,
            }

            # Stable loss and motion transfer share one depth partition,
            # and either branch can run without the other.
            stable_branch = gaussians_base is not None and lambda_stable > 0 and opt.use_eagr
            motion_branch = (
                gaussians_base is not None
                and use_eagr_motion_transfer
                and not stage_first_frame_only
            )
            if stable_branch or motion_branch:
                t_cur = float(viewpoint_cams[0].time)
                edit_camera = eagr.nearest_edited_camera(edited_cameras, t_cur)
                train_dataset = eagr_train_ds.dataset
                # Replay only another view captured at the same time.
                pool = eagr.indices_at_time(train_dataset, t_cur)
                pool = eagr.exclude_edit_pose(eagr_train_ds, pool, eagr_edit_pose_cam)
                subs = eagr.camera_path_filters(opt)
                if subs:
                    pool = eagr.filter_by_path(eagr_train_ds, pool, subs)
                gamma = float(getattr(opt, "eagr_gamma", 10.0))
                if edit_camera is not None and (motion_branch or pool):
                    _can_reuse = (
                        _main_render_depth is not None
                        and _main_render_time is not None
                        and abs(_main_render_time - float(edit_camera.time)) < 1e-6
                    )
                    if _can_reuse:
                        edited_depth = _main_render_depth.squeeze().float()
                    else:
                        edited_depth = (
                            render(
                                edit_camera,
                                gaussians,
                                pipe,
                                background,
                                stage="fine",
                                cam_type=edited_cam_type,
                            )["depth"]
                            .squeeze()
                            .float()
                        )
                    depth_key = (edit_camera.uid, round(float(edit_camera.time), 5))
                    edited_depth_cache = eagr_ctx.get("base_depth_edited_cpu")
                    if edited_depth_cache is not None and depth_key in edited_depth_cache:
                        reference_depth = edited_depth_cache[depth_key].to(
                            device=edited_depth.device, dtype=edited_depth.dtype
                        )
                    else:
                        with torch.no_grad():
                            reference_depth = (
                                render(
                                    edit_camera,
                                    gaussians_base,
                                    pipe,
                                    background,
                                    stage="fine",
                                    cam_type=edited_cam_type,
                                )["depth"]
                                .squeeze()
                                .float()
                            )
                    gate_map, eagr_motion_score = eagr.depth_partition(
                        edited_depth,
                        reference_depth,
                        gamma,
                        opt.eagr_gate_downscale,
                        image_tensor.shape[-2:],
                    )

                    if (
                        use_eagr_motion_transfer
                        and not stage_first_frame_only
                        and len(viewpoint_cams) == 1
                    ):
                        transfer_start = int(
                            getattr(
                                opt,
                                "eagr_motion_transfer_start_step",
                                500,
                            )
                        )
                        transfer_warmup = max(
                            1,
                            int(
                                getattr(
                                    opt,
                                    "eagr_motion_transfer_warmup_steps",
                                    1000,
                                )
                            ),
                        )
                        transfer_interval = max(
                            1,
                            int(
                                getattr(
                                    opt,
                                    "eagr_motion_transfer_loss_interval",
                                    2,
                                )
                            ),
                        )
                        if relative_iter > transfer_start:
                            eagr_transfer_ramp = min(
                                1.0,
                                float(relative_iter - transfer_start) / float(transfer_warmup),
                            )
                            eagr_transfer_loss_step = (
                                relative_iter - transfer_start - 1
                            ) % transfer_interval == 0
                            compute_transfer_loss = eagr_transfer_loss_step
                            (
                                eagr_transfer_loss,
                                eagr_support_scores,
                                eagr_transfer_stats,
                            ) = eagr.motion_transfer(
                                eagr_motion_transfer_cache,
                                gaussians,
                                gaussians_base,
                                render_pkg["means3D_deformed"],
                                viewpoint_cams[0],
                                render_pkg["depth"],
                                eagr_motion_score,
                                visibility_filter,
                                opt,
                                relative_iter,
                                compute_transfer_loss,
                            )

                    if stable_branch and len(pool) > 0:
                        ridx = random.choice(pool)
                        replay_cameras = eagr_ctx.get("eagr_minicams")
                        if replay_cameras is not None:
                            rcam = replay_cameras[ridx]
                        else:
                            rcam = eagr_train_ds[ridx]
                        pkg_e = render(
                            rcam,
                            gaussians,
                            pipe,
                            background,
                            stage="fine",
                            cam_type=scene.dataset_type,
                        )
                        replay_depth = pkg_e["depth"].squeeze().float()
                        replay_depth_cache = eagr_ctx.get("base_depth_train_cpu")
                        if replay_depth_cache is not None:
                            base_replay_depth = replay_depth_cache[ridx].to(
                                device=replay_depth.device, dtype=replay_depth.dtype
                            )
                        else:
                            with torch.no_grad():
                                base_replay_depth = (
                                    render(
                                        rcam,
                                        gaussians_base,
                                        pipe,
                                        background,
                                        stage="fine",
                                        cam_type=scene.dataset_type,
                                    )["depth"]
                                    .squeeze()
                                    .float()
                                )
                        gate_w = eagr.reproject_stability(gate_map, edit_camera, rcam, replay_depth)
                        if eagr_support_scores is not None:
                            support_map = eagr.project_support(
                                pkg_e["means3D_deformed"],
                                eagr_support_scores,
                                rcam,
                                replay_depth,
                                int(
                                    getattr(
                                        opt,
                                        "eagr_motion_transfer_support_dilation",
                                        5,
                                    )
                                ),
                            )
                            support_strength = float(
                                getattr(
                                    opt,
                                    "eagr_motion_transfer_support_strength",
                                    1.0,
                                )
                            )
                            support_relaxation = (
                                support_strength * eagr_transfer_ramp * support_map
                            ).clamp(0.0, 1.0)
                            gate_w = gate_w * (1.0 - support_relaxation)
                        per = F.smooth_l1_loss(
                            replay_depth, base_replay_depth.detach(), reduction="none", beta=1.0
                        )
                        stable_loss = (gate_w * per).mean()
                        loss = loss + lambda_stable * stable_loss

            if (
                use_eagr_motion_transfer
                and eagr_transfer_loss_step
                and eagr_transfer_stats["pairs"] > 0
            ):
                lambda_eagr_transfer = (
                    float(getattr(opt, "lambda_eagr_motion_transfer", 0.0)) * eagr_transfer_ramp
                )
                if bool(
                    getattr(
                        opt,
                        "eagr_motion_transfer_scale_sparse_updates",
                        True,
                    )
                ):
                    lambda_eagr_transfer *= max(
                        1,
                        int(
                            getattr(
                                opt,
                                "eagr_motion_transfer_loss_interval",
                                2,
                            )
                        ),
                    )
                eagr_transfer_weighted_loss = lambda_eagr_transfer * eagr_transfer_loss
                loss = loss + eagr_transfer_weighted_loss

            if (
                use_eagr_motion_transfer
                and eagr_transfer_ramp > 0
                and (eagr_transfer_stats["rebuilt"] or relative_iter % 100 == 0)
            ):
                print(
                    "[EAGR] "
                    f"mode={eagr_motion_transfer_mode} "
                    f"iter={iteration} rel={relative_iter} "
                    f"ramp={eagr_transfer_ramp:.3f} "
                    f"loss={float(eagr_transfer_loss.detach()):.6f} "
                    f"teachers={eagr_transfer_stats['teachers']} "
                    f"students={eagr_transfer_stats['students']} "
                    f"pairs={eagr_transfer_stats['pairs']}/"
                    f"{eagr_transfer_stats['pairs_before_confidence']} "
                    f"rigid_fits={eagr_transfer_stats['rigid_fits']} "
                    f"fit_q={eagr_transfer_stats['fit_confidence_mean']:.4f} "
                    f"fit_active={eagr_transfer_stats['fit_confidence_active']:.3f} "
                    f"fit_err={eagr_transfer_stats['fit_error_mean']:.4f} "
                    f"support_mean={eagr_transfer_stats['support_mean']:.4f} "
                    f"support_max={eagr_transfer_stats['support_max']:.4f} "
                    f"dynamic_floor={eagr_transfer_stats['dynamic_floor']:.6f}"
                )

            # Anchor deformation at t=0.
            lambda_t0_regularization = getattr(opt, "lambda_t0_regularization", 0.01)
            if stage_use_deform_reg and lambda_t0_regularization > 0:
                t0_cameras = [cam for cam in viewpoint_cams if abs(cam.time - 0.0) < 1e-6]
                if t0_cameras:
                    means3D = gaussians.get_xyz
                    scales = gaussians.get_scaling
                    rotations = gaussians.get_rotation
                    opacity = gaussians.get_opacity
                    shs = gaussians.get_features

                    time_tensor = torch.zeros((means3D.shape[0], 1), device=means3D.device)
                    means3D_deformed, _, _, _, _ = gaussians._deformation(
                        means3D, scales, rotations, opacity, shs, time_tensor
                    )
                    deformation = means3D_deformed - means3D
                    t0_reg_loss = torch.mean(deformation**2)
                    loss = loss + lambda_t0_regularization * t0_reg_loss

            # Temporal smoothness regularization.
            if stage_use_deform_reg and hyper.time_smoothness_weight != 0:
                tv_loss = gaussians.compute_regulation(
                    hyper.time_smoothness_weight, hyper.l1_time_planes, hyper.plane_tv_weight
                )
                loss += tv_loss
            if opt.lambda_dssim != 0:
                ssim_loss = ssim(image_tensor, gt_image_tensor)
                weighted_ssim_loss = opt.lambda_dssim * (1.0 - ssim_loss)
                loss += weighted_ssim_loss

            loss.backward()

            if not torch.isfinite(loss).all():
                print(f"[Warning] Non-finite loss at iteration {iteration}; skipping update.")
                gaussians.optimizer.zero_grad(set_to_none=True)
                iter_end.record()
                continue

            viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor)
            for idx in range(0, len(viewspace_point_tensor_list)):
                viewspace_point_tensor_grad = (
                    viewspace_point_tensor_grad + viewspace_point_tensor_list[idx].grad
                )

            iter_end.record()

            with torch.no_grad():
                ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
                ema_psnr_for_log = 0.4 * psnr_ + 0.6 * ema_psnr_for_log

                if iteration % 10 == 0:
                    progress_bar.set_postfix(
                        {
                            "Loss": f"{ema_loss_for_log:.{7}f}",
                            "psnr": f"{psnr_:.{2}f}",
                            "pts": f"{gaussians.get_xyz.shape[0]}",
                        }
                    )
                    progress_bar.update(10)

                if iteration == stage_end:
                    progress_bar.close()

                timer.pause()
                training_report(
                    tb_writer,
                    iteration,
                    Ll1,
                    loss,
                    l1_loss,
                    iter_start.elapsed_time(iter_end),
                    testing_iterations,
                    scene,
                    render,
                    [pipe, background],
                    "fine",
                    scene.dataset_type,
                )

                # Follow the original 4DGS densification schedule per stage.
                if stage_use_densify and relative_iter <= opt.densify_until_iter:
                    gaussians.max_radii2D[visibility_filter] = torch.max(
                        gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
                    )
                    gaussians.add_densification_stats(
                        viewspace_point_tensor_grad, visibility_filter
                    )

                    opacity_threshold = opt.opacity_threshold_fine_init - relative_iter * (
                        opt.opacity_threshold_fine_init - opt.opacity_threshold_fine_after
                    ) / max(opt.densify_until_iter, 1)
                    densify_threshold = opt.densify_grad_threshold_fine_init - relative_iter * (
                        opt.densify_grad_threshold_fine_init - opt.densify_grad_threshold_after
                    ) / max(opt.densify_until_iter, 1)

                    if (
                        relative_iter > opt.densify_from_iter
                        and relative_iter % opt.densification_interval == 0
                        and gaussians.get_xyz.shape[0] < 360000
                    ):
                        size_threshold = 20 if relative_iter > opt.opacity_reset_interval else None
                        gaussians.densify(
                            densify_threshold,
                            opacity_threshold,
                            scene.cameras_extent,
                            size_threshold,
                            5,
                            5,
                            scene.model_path,
                            iteration,
                            "fine",
                        )

                    if (
                        relative_iter > opt.pruning_from_iter
                        and relative_iter % opt.pruning_interval == 0
                        and gaussians.get_xyz.shape[0] > 200000
                    ):
                        size_threshold = 20 if relative_iter > opt.opacity_reset_interval else None
                        gaussians.prune(
                            densify_threshold,
                            opacity_threshold,
                            scene.cameras_extent,
                            size_threshold,
                        )

                    if (
                        relative_iter % opt.opacity_reset_interval == 0
                        and relative_iter < stage_total_iters
                    ):
                        print("reset opacity")
                        gaussians.reset_opacity()

                # Save one final paper checkpoint.
                if iteration == final_iter:
                    print(
                        f"\n[ITER {iteration}] Saving Gaussians as "
                        f"iteration_{final_iter}{output_suffix}"
                    )
                    scene.save(final_iter, "fine", save_suffix=output_suffix)
                    print(f"Gaussian count: {gaussians.get_xyz.shape[0]}")

                timer.start()

                if freeze_original:
                    gaussians.mask_original_static_grad()
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

    print("\nOptimization complete.")
    print(f"Checkpoint saved to point_cloud/iteration_{final_iter}{output_suffix}/")


def training(
    dataset,
    hyper,
    opt,
    pipe,
    testing_iterations,
    saving_iterations,
    checkpoint_iterations,
    checkpoint,
    debug_from,
    expname,
):
    tb_writer = prepare_output_and_logger(expname)
    gaussians = GaussianModel(dataset.sh_degree, hyper)
    dataset.model_path = args.model_path
    timer = Timer()
    timer.start()

    # Paper editing path: optimize from precomputed supervised-view frames.
    if hasattr(args, "edited_images_dir") and args.edited_images_dir:
        save_suffix = getattr(args, "save_suffix", "")
        no_freeze_stage2 = getattr(args, "no_freeze_stage2", False)
        stage2_no_densify = getattr(args, "stage2_no_densify", False)
        load_edited_images_and_train(
            dataset,
            hyper,
            opt,
            pipe,
            testing_iterations,
            saving_iterations,
            checkpoint_iterations,
            checkpoint,
            debug_from,
            expname,
            edited_images_dir=args.edited_images_dir,
            save_suffix=save_suffix,
            no_freeze_stage2=no_freeze_stage2,
            stage2_no_densify=stage2_no_densify,
        )
    else:
        scene = Scene(dataset, gaussians, load_iteration=checkpoint)
        # Skip coarse reconstruction when resuming a later checkpoint.
        checkpoint_int = int(checkpoint) if checkpoint else 0
        if checkpoint_int < opt.coarse_iterations:
            scene_reconstruction(
                dataset,
                opt,
                hyper,
                pipe,
                testing_iterations,
                saving_iterations,
                checkpoint_iterations,
                checkpoint,
                debug_from,
                gaussians,
                scene,
                "coarse",
                tb_writer,
                opt.coarse_iterations,
                timer,
            )
        else:
            print(f"Skipping coarse stage: checkpoint {checkpoint_int} >= {opt.coarse_iterations}.")
        scene_reconstruction(
            dataset,
            opt,
            hyper,
            pipe,
            testing_iterations,
            saving_iterations,
            checkpoint_iterations,
            checkpoint,
            debug_from,
            gaussians,
            scene,
            "fine",
            tb_writer,
            opt.iterations,
            timer,
        )


def prepare_output_and_logger(expname):
    if args.model_path:
        print("Using provided model_path: {}".format(args.model_path))
    else:
        args.model_path = os.path.join("./output", expname or "default")

    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


def training_report(
    tb_writer,
    iteration,
    Ll1,
    loss,
    l1_loss,
    elapsed,
    testing_iterations,
    scene: Scene,
    renderFunc,
    renderArgs,
    stage,
    dataset_type,
):
    if tb_writer:
        tb_writer.add_scalar(f"{stage}/train_loss_patches/l1_loss", Ll1.item(), iteration)
        tb_writer.add_scalar(f"{stage}/train_loss_patchestotal_loss", loss.item(), iteration)
        tb_writer.add_scalar(f"{stage}/iter_time", elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        #
        validation_configs = (
            {
                "name": "test",
                "cameras": [
                    scene.getTestCameras()[idx % len(scene.getTestCameras())]
                    for idx in range(10, 5000, 299)
                ],
            },
            {
                "name": "train",
                "cameras": [
                    scene.getTrainCameras()[idx % len(scene.getTrainCameras())]
                    for idx in range(10, 5000, 299)
                ],
            },
        )

        for config in validation_configs:
            if config["cameras"] and len(config["cameras"]) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config["cameras"]):
                    image = torch.clamp(
                        renderFunc(
                            viewpoint,
                            scene.gaussians,
                            stage=stage,
                            cam_type=dataset_type,
                            *renderArgs,
                        )["render"],
                        0.0,
                        1.0,
                    )
                    if dataset_type == "PanopticSports":
                        gt_image = torch.clamp(viewpoint["image"].to("cuda"), 0.0, 1.0)
                    else:
                        gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    try:
                        if tb_writer and (idx < 5):
                            tb_writer.add_images(
                                stage
                                + "/"
                                + config["name"]
                                + "_view_{}/render".format(viewpoint.image_name),
                                image[None],
                                global_step=iteration,
                            )
                            if iteration == testing_iterations[0]:
                                tb_writer.add_images(
                                    stage
                                    + "/"
                                    + config["name"]
                                    + "_view_{}/ground_truth".format(viewpoint.image_name),
                                    gt_image[None],
                                    global_step=iteration,
                                )
                    except:
                        pass
                    l1_test += l1_loss(image, gt_image).mean().double()
                    # mask=viewpoint.mask

                    psnr_test += psnr(image, gt_image, mask=None).mean().double()
                psnr_test /= len(config["cameras"])
                l1_test /= len(config["cameras"])
                print(
                    "\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(
                        iteration, config["name"], l1_test, psnr_test
                    )
                )

                if tb_writer:
                    tb_writer.add_scalar(
                        stage + "/" + config["name"] + "/loss_viewpoint - l1_loss",
                        l1_test,
                        iteration,
                    )
                    tb_writer.add_scalar(
                        stage + "/" + config["name"] + "/loss_viewpoint - psnr",
                        psnr_test,
                        iteration,
                    )

        if tb_writer:
            tb_writer.add_histogram(
                f"{stage}/scene/opacity_histogram", scene.gaussians.get_opacity, iteration
            )

            tb_writer.add_scalar(
                f"{stage}/total_points", scene.gaussians.get_xyz.shape[0], iteration
            )
            tb_writer.add_scalar(
                f"{stage}/deformation_rate",
                scene.gaussians._deformation_table.sum() / scene.gaussians.get_xyz.shape[0],
                iteration,
            )
            tb_writer.add_histogram(
                f"{stage}/scene/motion_histogram",
                scene.gaussians._deformation_accum.mean(dim=-1) / 100,
                iteration,
                max_bins=500,
            )

        torch.cuda.empty_cache()


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


if __name__ == "__main__":
    # Configure reconstruction or action editing.
    torch.cuda.empty_cache()
    parser = ArgumentParser(description="Training script parameters")
    setup_seed(6666)
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[3000, 7000, 14000])
    parser.add_argument(
        "--save_iterations",
        nargs="+",
        type=int,
        default=[10000, 14000, 15000, 16000, 20000, 30000, 40000, 50000, 60000],
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--expname", type=str, default="")
    parser.add_argument("--configs", type=str, default="")
    parser.add_argument(
        "--edited_images_dir",
        type=str,
        default=None,
        help="Directory containing edited frames and edited_images_metadata.json.",
    )
    parser.add_argument(
        "--save_suffix",
        type=str,
        default="",
        help="Optional suffix for the final checkpoint directory.",
    )
    parser.add_argument("--no_freeze_stage2", action="store_true", default=False)
    parser.add_argument("--stage2_no_densify", action="store_true", default=False)

    args = parser.parse_args(sys.argv[1:])
    if args.configs:
        args = merge_hparams(args, args.configs)
    if args.edited_images_dir and not args.start_checkpoint:
        parser.error("Action editing requires --start_checkpoint.")
    args.save_iterations.append(args.iterations)
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # The interactive viewer is only used for 4DGS reconstruction.
    try:
        if not args.edited_images_dir:
            network_gui.init(args.ip, args.port)
    except OSError as e:
        if "Address already in use" in str(e):
            print(f"Warning: port {args.port} is occupied; continuing without the GUI.")
        else:
            raise
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(
        lp.extract(args),
        hp.extract(args),
        op.extract(args),
        pp.extract(args),
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from,
        args.expname,
    )

    # All done
    print("\nTraining complete.")
