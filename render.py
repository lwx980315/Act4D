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

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import imageio.v2 as imageio
import torch
from torchvision.utils import save_image
from tqdm import tqdm

from arguments import ModelHiddenParams, ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import GaussianModel, Scene
from utils.general_utils import safe_state
from utils.params_utils import merge_hparams


def render_set(model_path, name, iteration, views, gaussians, pipeline, background, cam_type):
    """Write frames and video as each view is rendered to bound memory use."""
    if not len(views):
        print(f"Skipping empty split: {name}")
        return

    output = Path(model_path) / name / f"ours_{iteration}"
    (output / "renders").mkdir(parents=True, exist_ok=True)
    save_gt = name in ("train", "test")
    if save_gt:
        (output / "gt").mkdir(exist_ok=True)

    elapsed = 0.0
    with imageio.get_writer(str(output / "video_rgb.mp4"), fps=30) as writer:
        for index, view in enumerate(tqdm(views, desc=f"Rendering {name}")):
            start = perf_counter()
            frame = render(view, gaussians, pipeline, background, cam_type=cam_type)["render"].cpu()
            elapsed += perf_counter() - start

            filename = f"{index:05d}.png"
            save_image(frame, output / "renders" / filename)
            if save_gt:
                gt = view["image"] if cam_type == "PanopticSports" else view.original_image
                save_image(gt[:3], output / "gt" / filename)

            rgb = frame.clamp(0, 1).mul(255).byte().permute(1, 2, 0)
            writer.append_data(rgb.numpy())

    print(f"{name}: {len(views) / elapsed:.2f} FPS")


@torch.no_grad()
def render_sets(
    dataset, hyperparam, iteration, pipeline, skip_train, skip_test, skip_video, iteration_suffix=""
):
    gaussians = GaussianModel(dataset.sh_degree, hyperparam)
    scene = Scene(
        dataset,
        gaussians,
        load_iteration=iteration,
        load_iteration_suffix=iteration_suffix,
        shuffle=False,
    )
    color = 1.0 if dataset.white_background else 0.0
    background = torch.full((3,), color, dtype=torch.float32, device="cuda")
    checkpoint = f"{scene.loaded_iter}{iteration_suffix}"

    splits = (
        ("train", scene.getTrainCameras, skip_train),
        ("test", scene.getTestCameras, skip_test),
        ("video", scene.getVideoCameras, skip_video),
    )
    for name, get_views, skip in splits:
        if not skip:
            render_set(
                dataset.model_path,
                name,
                checkpoint,
                get_views(),
                gaussians,
                pipeline,
                background,
                scene.dataset_type,
            )


if __name__ == "__main__":
    parser = ArgumentParser(description="Render an Act4D checkpoint.")
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)
    hyperparam = ModelHiddenParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--iteration_suffix", default="", help="Suffix used with --save_suffix.")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--skip_video", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--configs", help="Path to a trusted Python configuration file.")

    args = get_combined_args(parser)
    if args.configs:
        args = merge_hparams(args, args.configs)
    if not args.source_path:
        parser.error("Specify --source_path for a checkpoint without a saved scene path.")

    print("Rendering", args.model_path)
    safe_state(args.quiet)
    render_sets(
        model.extract(args),
        hyperparam.extract(args),
        args.iteration,
        pipeline.extract(args),
        args.skip_train,
        args.skip_test,
        args.skip_video,
        args.iteration_suffix,
    )
