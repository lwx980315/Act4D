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

import ast
import os
from argparse import ArgumentParser, Namespace
from pathlib import Path


class ParamGroup:
    def __init__(self, parser: ArgumentParser, name: str, fill_none=False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            option = key.lstrip("_")
            flags = ["--" + option]
            if key.startswith("_"):
                flags.append("-" + option[0])
            default = None if fill_none else value
            if isinstance(value, bool):
                group.add_argument(*flags, default=default, action="store_true")
            else:
                parse = ast.literal_eval if isinstance(value, (list, dict)) else type(value)
                group.add_argument(*flags, default=default, type=str if value is None else parse)

    def extract(self, args):
        group = Namespace()
        for key, default in vars(self).items():
            option = key.lstrip("_")
            value = getattr(args, option, None)
            setattr(group, option, default if value is None else value)
        return group


class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = True
        self.data_device = "cuda"
        self.eval = True
        self.render_process = False
        self.add_points = False
        self.extension = ".png"
        self.llffhold = 8
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g


class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")


class ModelHiddenParams(ParamGroup):
    def __init__(self, parser):
        self.net_width = 64
        self.timebase_pe = 4
        self.defor_depth = 1
        self.posebase_pe = 10
        self.scale_rotation_pe = 2
        self.opacity_pe = 2
        self.timenet_width = 64
        self.timenet_output = 32
        self.bounds = 1.6
        self.plane_tv_weight = 0.0001
        self.time_smoothness_weight = 0.01
        self.l1_time_planes = 0.0001
        self.kplanes_config = {
            "grid_dimensions": 2,
            "input_coordinate_dim": 4,
            "output_coordinate_dim": 32,
            "resolution": [64, 64, 64, 25],  # x, y, z, time
        }
        self.multires = [1, 2, 4, 8]
        self.no_dx = False
        self.no_grid = False
        self.no_ds = False
        self.no_dr = False
        self.no_do = True
        self.no_dshs = True
        self.empty_voxel = False
        self.grid_pe = 0
        self.static_mlp = False
        self.apply_rotation = False
        self.use_mard = False
        super().__init__(parser, "ModelHiddenParams")


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.dataloader = False
        self.zerostamp_init = False
        self.custom_sampler = None
        self.iterations = 30_000
        self.edit_iterations = 60_000
        self.stage1_iterations = 0
        self.coarse_iterations = 3000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 20_000
        self.deformation_lr_init = 0.00016
        self.deformation_lr_final = 0.000016
        self.deformation_lr_delay_mult = 0.01
        self.grid_lr_init = 0.0016
        self.grid_lr_final = 0.00016

        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0
        self.lambda_lpips = 0
        self.weight_constraint_init = 1
        self.weight_constraint_after = 0.2
        self.weight_decay_iteration = 5000
        self.opacity_reset_interval = 3000
        self.densification_interval = 100
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold_coarse = 0.0002
        self.densify_grad_threshold_fine_init = 0.0002
        self.densify_grad_threshold_after = 0.0002
        self.pruning_from_iter = 500
        self.pruning_interval = 100
        self.opacity_threshold_coarse = 0.005
        self.opacity_threshold_fine_init = 0.005
        self.opacity_threshold_fine_after = 0.005
        self.batch_size = 1
        self.add_point = False
        # Keep the deformation anchored at the first frame.
        self.lambda_t0_regularization = 0.01
        # Optional deformation-grid reset before action editing.
        self.reset_deformation_grids = False
        self.grid_lr_init_reset = 5e-3
        # Edit-Aware Geometric Regularization (EAGR): stable-region branch.
        self.use_eagr = False
        self.lambda_eagr_stage1 = 0.05
        self.lambda_eagr_stage2 = 0.01
        self.eagr_gamma = 10.0
        self.eagr_gate_downscale = 1
        self.eagr_use_base_depth_cache = True
        self.eagr_train_cam_path_substrings = ""

        # Load the editable scene and frozen reference from explicit iterations.
        self.load_scene_iteration = -1
        self.load_scene_iteration_suffix = ""
        self.eagr_base_iteration = -1
        self.eagr_base_iteration_suffix = ""

        # EAGR: confidence-gated one-hop rigid motion transfer.
        self.use_eagr_motion_transfer = False
        self.eagr_motion_transfer_mode = "rigid"
        self.lambda_eagr_motion_transfer = 0.0
        self.eagr_motion_transfer_k = 4
        self.eagr_motion_transfer_candidate_k = 12
        self.eagr_motion_transfer_samples = 3
        self.eagr_motion_transfer_teacher_threshold = 0.10
        self.eagr_motion_transfer_min_residual = 0.0005
        self.eagr_motion_transfer_min_base_motion = 0.001
        self.eagr_motion_transfer_dynamic_quantile = 0.65
        self.eagr_motion_transfer_min_affinity = 0.05
        self.eagr_motion_transfer_max_teachers = 512
        self.eagr_motion_transfer_start_step = 500
        self.eagr_motion_transfer_warmup_steps = 1000
        self.eagr_motion_transfer_rebuild_interval = 1000
        self.eagr_motion_transfer_rebuild_growth = 0.05
        self.eagr_motion_transfer_loss_interval = 2
        self.eagr_motion_transfer_scale_sparse_updates = True
        self.eagr_motion_transfer_support_dilation = 5
        self.eagr_motion_transfer_support_strength = 1.0
        self.eagr_motion_transfer_use_fit_confidence = True
        self.eagr_motion_transfer_fit_confidence_tau = 0.25
        self.eagr_motion_transfer_min_fit_confidence = 0.10
        self.eagr_motion_transfer_fit_k = 4
        super().__init__(parser, "Optimization Parameters")


def _read_saved_args(path):
    """Read the 4DGS Namespace(...) format without executing checkpoint code."""
    node = ast.parse(path.read_text(encoding="utf-8").strip(), mode="eval").body
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Namespace"
        and not node.args
        and all(item.arg is not None for item in node.keywords)
    ):
        raise ValueError(f"Expected Namespace(...) in {path}")
    return {item.arg: ast.literal_eval(item.value) for item in node.keywords}


def get_combined_args(parser: ArgumentParser):
    """Use saved scene settings as defaults for the rendering command."""
    args = parser.parse_args()
    if not args.model_path:
        parser.error("Specify --model_path to select a checkpoint directory.")
    path = Path(args.model_path) / "cfg_args"
    if not path.is_file():
        return args

    saved = _read_saved_args(path)
    # Only run a Python config when the user explicitly passes --configs.
    saved.pop("configs", None)
    return parser.parse_args(namespace=Namespace(**saved))
