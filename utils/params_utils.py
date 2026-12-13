# Modified for Act4D from hustvl/4DGaussians.

from runpy import run_path


def merge_hparams(args, config_path):
    """Apply the parameter groups from a trusted Python configuration file."""
    config = run_path(config_path)
    for group in ("OptimizationParams", "ModelHiddenParams", "ModelParams", "PipelineParams"):
        vars(args).update(config.get(group, {}))
    return args
