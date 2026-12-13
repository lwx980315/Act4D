# Act4D: Rewriting Gaussian Dynamics for Text-Driven 4D Scene Action Editing

Wenxiang Liu\*, Kecheng Tang\*, Zhao Zhang, Jingzhong Lin, Changbo Wang, Lan Xu, Gaoqi He  
\* Equal contribution

Act4D uses a single edited video to change the action in a pretrained 4D Gaussian Splatting (4DGS) scene. The edited scene can then be rendered from new viewpoints.

![Act4D uses single-view supervision to rewrite Gaussian motion and preserve geometry across views.](assets/pipeline.png)

## Method

- **[Motion-Adaptive Residual Deformation (MARD)](scene/deformation.py)** adds a gated residual to the pretrained position offsets. See `Deformation.apply_mard`.
- **[Edit-Aware Geometric Regularization (EAGR)](scene/eagr.py)** uses depth differences to protect stable regions and transfer reliable motion to hidden Gaussians. See `depth_partition` and `motion_transfer`.

## Setup

Use Linux, Python 3.10 or 3.11, an NVIDIA GPU, and a CUDA toolkit compatible with your [PyTorch and torchvision](https://pytorch.org/get-started/locally/) installation. Install the GLM headers (`libglm-dev` on Ubuntu) before building the included CUDA extensions.

```bash
git clone https://github.com/lwx980315/Act4D.git
cd Act4D
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation ./submodules/simple-knn ./submodules/depth-diff-gaussian-rasterization
```

## Inputs

Provide the source scene, its pretrained checkpoint, and the edited frames. The paper used Seedance 2.0 for video editing. This step is external. Datasets, videos, and weights are not included.

| Scene | Source files | Editing view | Held-out view |
| --- | --- | --- | --- |
| DyNeRF | `cam*.mp4`, `poses_bounds.npy`, `points3D_downsample2.ply` | `cam16` | `cam00` |
| PanopticSports | `ims/`, `train_meta.json`, `test_meta.json`, `init_pt_cld.npz` | `cam29` | `cam00` |

Place `point_cloud.ply` and `deformation.pth` in `RUN/point_cloud/iteration_14000/`. Use the same scene coordinates and deformation architecture as the [configuration](arguments/configs/act4d.py).

In `EDITS/edited_images_metadata.json`, list one entry per frame in `cameras`. Use the source camera's transposed world-to-camera rotation `R`, translation `T`, fields of view in radians, and normalized timestamp `fid`. Each `uid` must be unique. Image paths are relative to the JSON file.

```json
{
  "cameras": [
    {
      "uid": 0, "image_path": "frames/00000.png", "fid": 0.0,
      "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "T": [0, 0, 0],
      "FoVx": 1.1, "FoVy": 0.7
    }
  ]
}
```

## Train and render

Replace `SCENE`, `RUN`, and `EDITS` with your directories. [Training](train.py) starts at iteration 14,000. **Static Adaptation** uses the first edited frame for 3,000 steps. **Dynamic Rewriting** uses the full video for 7,000 steps.

```bash
python train.py -s SCENE -m RUN --configs arguments/configs/act4d.py \
  --start_checkpoint 14000 --edited_images_dir EDITS

python render.py -s SCENE -m RUN --configs arguments/configs/act4d.py \
  --iteration 24000 --skip_train --skip_video
```

[Rendering](render.py) writes the held-out frames and `video_rgb.mp4` to `RUN/test/ours_24000/`. Omit the skip flags to render all splits.

This release follows the paper's freezing schedule. It disables MARD for the reference model and Stage 1, and freezes existing Gaussian attributes from the start of Stage 2. These corrections can change results relative to the submission code.

## Acknowledgments and license

Act4D builds on [4DGaussians](https://github.com/hustvl/4DGaussians), [Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [simple-knn](https://gitlab.inria.fr/bkerbl/simple-knn), and [depth-diff-gaussian-rasterization](https://github.com/ingra14m/depth-diff-gaussian-rasterization).

The [Gaussian Splatting license](LICENSE.md) limits use to non-commercial research and evaluation. See [third-party licenses](licenses/) and the notices in the source files.
