#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
: "${OPTIX_ROOT:?Set OPTIX_ROOT to the extracted NVIDIA OptiX 7.5 SDK directory}"
export OPTIX_ROOT="$(cd -- "$OPTIX_ROOT" && pwd)"
test -f "$OPTIX_ROOT/include/optix.h"
test -f /usr/include/eigen3/Eigen/Core

python -c 'import torch; assert torch.cuda.is_available(), "CUDA-enabled PyTorch and an NVIDIA GPU are required"'
arch="$(python -c 'import torch; major, minor = torch.cuda.get_device_capability(); print(f"{major}{minor}")')"
cmake -S submodules/surfel_tracer_double -B submodules/surfel_tracer_double/build \
    -DCMAKE_BUILD_TYPE=Release -DTCNN_CUDA_ARCHITECTURES="$arch"
cmake --build submodules/surfel_tracer_double/build --parallel "${MAX_JOBS:-4}"
MAX_JOBS="${MAX_JOBS:-4}" python -m pip install --no-build-isolation --no-deps \
    ./submodules/diff-surfel-rasterization ./submodules/simple-knn \
    ./submodules/raytracing ./submodules/surfel_tracer_double
python -c 'import torch, inspect, _raytracing, diff_surfel_rasterization; from simple_knn._C import distCUDA2; from surfel_tracer import GaussianTracer; assert "light_shs" in inspect.signature(GaussianTracer.trace).parameters'
