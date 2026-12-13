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
from pathlib import Path


def mkdir_p(folder_path):
    Path(folder_path).mkdir(parents=True, exist_ok=True)


def searchForMaxIteration(folder, suffix=""):
    """Find the latest fine checkpoint with the requested run suffix."""
    iterations = []
    for path in Path(folder).glob("iteration_*"):
        if path.is_dir() and path.name.endswith(suffix):
            value = path.name.removeprefix("iteration_").removesuffix(suffix)
            if value.isdigit():
                iterations.append(int(value))
    if not iterations:
        raise FileNotFoundError(f"No matching checkpoint in {folder} for suffix {suffix!r}")
    return max(iterations)
