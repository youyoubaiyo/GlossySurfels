import csv
import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import torch
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from arguments.glossysurfels import ModelParams, OptimizationParams, PipelineParams, get_combined_args
from gaussian_renderer.glossysurfels import (
    render_sh_initialization,
    render_mesh_reflections,
    render_environment_reflections,
    render_glossysurfels,
    render_glossysurfels_relight,
    render_primitive_pbr,
)
from scene import Scene
from scene.glossysurfels_model import GlossySurfelsModel


RENDER_FNS = {
    "initial": render_sh_initialization,
    "volume": render_primitive_pbr,
    "surfel": render_mesh_reflections,
    "surfel2": render_environment_reflections,
    "gs": render_glossysurfels,
    "gs_relight": render_glossysurfels_relight,
}


def file_size_mb(path):
    path = Path(path)
    return path.stat().st_size / (1024.0 * 1024.0) if path.exists() else None


def write_csv_row(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def mean(xs):
    return sum(xs) / max(len(xs), 1)


def profile_render(dataset, iteration, pipe, args):
    with torch.no_grad():
        gaussians = GlossySurfelsModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        gaussians.disable_light_probe = getattr(args, "disable_light_probe", False)
        gaussians.disable_relocation = getattr(args, "disable_relocation", False)
        gaussians.disable_depth_filter = getattr(args, "disable_depth_filter", False)

        if hasattr(gaussians, "build_bvh"):
            gaussians.build_bvh()
        if hasattr(gaussians.get_envmap_1, "build_mips"):
            gaussians.get_envmap_1.build_mips()
        if getattr(scene, "light_rotate", False) and hasattr(gaussians.get_envmap_1, "set_transform"):
            transform = torch.tensor(
                [[0, -1, 0], [0, 0, 1], [-1, 0, 0]],
                dtype=torch.float32,
                device="cuda",
            )
            gaussians.get_envmap_1.set_transform(transform)

        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        views = scene.getTestCameras() if args.split == "test" else scene.getTrainCameras()
        if args.limit > 0:
            views = views[: args.limit]
        render_fn = RENDER_FNS[args.render_fn]

        pipe.profile_ray_tracing = args.profile_ray_tracing
        pipe.profile_render_components = args.profile_render_components

        timings = []
        tracing_timings = []
        valid_pixels = []

        torch.cuda.reset_peak_memory_stats()
        for idx, view in enumerate(tqdm(views, desc=f"Profiling {args.variant}")):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()
            pkg = render_fn(view, gaussians, pipe, background, srgb=getattr(args, "srgb", False), opt=args)
            end.record()
            torch.cuda.synchronize()

            elapsed = start.elapsed_time(end)
            if idx >= args.warmup:
                timings.append(elapsed)
                tracing_timings.append(float(pkg.get("tracing_time_ms", 0.0)))
                valid_pixels.append(int(pkg.get("profile", {}).get("valid_reflection_pixels", 0)))

        render_ms = mean(timings)
        tracing_ms = mean(tracing_timings)
        peak_mem_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

        point_cloud_path = Path(dataset.model_path) / "point_cloud" / f"iteration_{scene.loaded_iter}" / "point_cloud.ply"
        checkpoint_path = Path(dataset.model_path) / f"chkpnt{scene.loaded_iter}.pth"

        result = {
            "variant": args.variant,
            "model_path": dataset.model_path,
            "split": args.split,
            "iteration": scene.loaded_iter,
            "render_fn": args.render_fn,
            "num_views": max(len(views) - args.warmup, 0),
            "render_ms_per_view": render_ms,
            "fps": 1000.0 / render_ms if render_ms > 0 else 0.0,
            "reflection_trace_ms_per_view": tracing_ms,
            "valid_reflection_pixels_avg": mean(valid_pixels),
            "cuda_peak_memory_mb": peak_mem_mb,
            "point_cloud_mb": file_size_mb(point_cloud_path),
            "checkpoint_mb": file_size_mb(checkpoint_path),
        }

        out_json = Path(args.output_json) if args.output_json else Path(dataset.model_path) / f"profile_render_{args.variant}.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if args.output_csv:
            write_csv_row(args.output_csv, result)

        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description="Profile RefGaussian/GlossySurfels rendering FPS, reflection tracing time, and memory.")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    OptimizationParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--render_fn", choices=sorted(RENDER_FNS.keys()), default="gs")
    parser.add_argument("--variant", default="full")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--output_json", default=None)
    parser.add_argument("--output_csv", default=None)
    args = get_combined_args(parser)

    torch.backends.cudnn.benchmark = True
    profile_render(model.extract(args), args.iteration, pipeline.extract(args), args)
