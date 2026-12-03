# GlossySurfels

Research code for [GlossySurfels: Glossy Reflection with Gaussian Surfels](https://doi.org/10.1145/3767308.3835755), ACM Multimedia 2026. GlossySurfels initializes geometry with per-primitive shading, then jointly optimizes geometry, material, and lighting with deferred mirror-direction ray tracing.

The original launchers (`run_re.py`, `run_mesh.py`, and `run_ablation.py`) and visualization scripts are included. Some contain hard-coded AutoDL paths that need to be adapted to your machine. Use the commands below for a fresh installation.

## Install on Linux

The reference setup is Ubuntu 22.04 with Python 3.10, an NVIDIA GPU and a compatible driver, GCC/G++ 11, and the CUDA 12.6 toolkit including `nvcc` and `bin2c`. The pinned setup below is provided for reproduction. A complete build and GPU run on this stack have yet to be verified for this archive.

Install the [NVIDIA OptiX 7.5 SDK](https://developer.nvidia.com/designworks/optix/downloads/legacy) separately. Run the following from the extracted repository root, with `OPTIX_ROOT` pointing to the SDK directory containing `include/optix.h`.

```bash
sudo apt-get install build-essential cmake git python3.10-venv libeigen3-dev libgl1 libglib2.0-0
python3.10 -m venv .venv
source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
export OPTIX_ROOT=/path/to/NVIDIA-OptiX-SDK-7.5.0-linux64

python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation 'git+https://github.com/NVlabs/nvdiffrast.git@v0.3.5'
bash tools/install_extensions.sh
```

The extension script builds the probe-capable tracer from `surfel_tracer_double` and checks the installed `GaussianTracer.trace` interface. The first render may also compile the cubemap kernels. Install `requirements-priors.txt` only for runs using `--load_prior`. The first such run downloads the Marigold models referenced by the code, and `GLOSSYSURFELS_PRIOR_CACHE` overrides the cache directory.

## Smoke test

```bash
python tools/smoke_test.py --work_dir outputs/smoke
```

This generates a small Blender-format scene, trains for three iterations across the rendering-stage transition, and renders one held-out image. It checks for the checkpoint, point cloud, image and metrics JSON. It uses no benchmark data, priors, or LPIPS weights. Add `--generate_only` to validate just the fixture generator on a CPU machine with Pillow installed. Pick a fresh output directory for each run.

## Train and evaluate

For [NeRO Glossy Synthetic](https://liuyuan-pal.github.io/NeRO/), the training input uses Blender-format cameras. The [Ref-Gaussian data preparation instructions](https://github.com/LogosIntelligenceLab/ref-gaussian#dateset) link the upstream benchmarks and the `nero2blender.py` converter for the original camera files. Place the prepared scene under `data/glossy/potion_blender/` with `transforms_train.json`, `transforms_test.json`, and the image paths named by those files. A supplied `points3d.ply` is used for initialization; otherwise the loader creates one. COLMAP scenes use `sparse/0/` and `images/`.

### Glossy Synthetic example

The following parameters are taken from the saved Potion configuration. They enable the Marigold prior and use the saved 128-pixel cubemap setting.

```bash
python -m pip install -r requirements-priors.txt
python train_glossysurfels.py -s data/glossy/potion_blender -m outputs/potion \
    --eval -w --iterations 50000 --volume_render_until_iter 7000 --gs_trace_iter 7000 \
    --indirect_from_iter 30000 --relocate_until_iter 35000 --envmap_resolution 128 \
    --lambda_mask_entropy 0.05 --hit_normal_loss 1 --load_prior

python render_glossysurfels.py -s data/glossy/potion_blender -m outputs/potion \
    --eval --iteration 50000 --skip_train
```

Render outputs and `nvs_results.json` are under `outputs/potion/test/`. LPIPS uses pretrained weights downloaded on first use. Add `--no_lpips` to skip that metric. The [real-scene schedule in the paper](https://doi.org/10.1145/3767308.3835755) uses `--iterations 20000 --volume_render_until_iter 3000 --gs_trace_iter 3000 --densify_until_iter 10000 --relocate_until_iter 10000`. The saved local real-scene configurations were from other runs and have not been matched to the paper tables.

### Geometry

```bash
python eval_mesh_glossy.py -s data/glossy/potion_blender \
    -c outputs/potion/chkpnt50000.pth -e potion --envmap_resolution 128
python mesh_eval.py --gt data/glossy_gt/potion.ply \
    --rec outputs/potion/test_mesh/potion/tsdf_fusion.ply --n 200000
```

### Relighting

Supply `corridor.exr`, `golf.exr`, and `neon.exr` in `--envmap_dir`. The source directory contains one prepared test-view directory per environment, such as `potion_corridor_blender/` with `transforms_test.json` and the ground-truth images.

```bash
python eval_relighting_glossy.py -s data/relight_gt --envmap_dir data/envmaps \
    -c outputs/potion/chkpnt50000.pth -e potion --envmap_resolution 128
```

The supplied relighting scripts default to the original 90-degree yaw. The result JSON is written under `outputs/potion/test_rli/potion/`. Use checkpoints from trusted sources. Datasets, test illumination, and trained weights are obtained separately.

## License

See [LICENSE.md](LICENSE.md) for the inherited Gaussian-Splatting research license. Preserve the upstream notices when redistributing this source.

## Third-party components

| Component | Origin and license |
| --- | --- |
| Main training and rendering code | Based on [IRGS](https://github.com/fudan-zvg/IRGS) at commit `1461869c0da84f26aebd8bb6d1caaa8a7bd91326`, including its use of 2D Gaussian Splatting and Ref-Gaussian. See [LICENSE.md](LICENSE.md) and source headers. |
| Surfel tracing | `submodules/surfel_tracer_double` is the modified IRGS tracing implementation. Its [NVIDIA](submodules/surfel_tracer_double/LICENSE_NVIDIA) and [KIUI](submodules/surfel_tracer_double/LICENSE_KIUI) notices are included. The separate OptiX SDK headers are supplied by the user under NVIDIA's SDK terms. |
| Surfel rasterization and simple-knn | Bundled CUDA sources retain their [rasterizer](submodules/diff-surfel-rasterization/LICENSE.md) and [simple-knn](submodules/simple-knn/LICENSE.md) licenses. |
| Mesh ray tracing | Upstream [ashawkey/raytracing](https://github.com/ashawkey/raytracing) source is bundled with its [license](submodules/raytracing/LICENSE) and [NVIDIA notice](submodules/raytracing/LICENSE_NVIDIA). Eigen is an external build dependency. |
| GLM | Vendored headers retain the [rasterizer copy's license](submodules/diff-surfel-rasterization/third_party/glm/copying.txt) and the [tracer copy's license](submodules/surfel_tracer_double/include/glm/copying.txt). |
| nvdiffrec rendering utilities | `scene/renderutils` contains NVIDIA rendering utilities inherited through IRGS. See the included [nvdiffrec license](scene/renderutils/LICENSE_NVDIFFREC.txt). |
| nvdiffrast | Installed separately from the [NVlabs repository](https://github.com/NVlabs/nvdiffrast) under its NVIDIA Source Code License. |
| LPIPS | The wrapper inherited through Gaussian Splatting is distributed with the [LPIPS-PyTorch license](lpipsPyTorch/LICENSE.txt). Model weights are downloaded separately. |
| BRDF lookup table | `assets/bsdf_256_256.bin` is the lookup table shipped in the referenced IRGS snapshot. It is required by the renderer. |
