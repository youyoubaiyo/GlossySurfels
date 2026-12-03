import csv
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from argparse import ArgumentParser
from pathlib import Path


VARIANTS = {
    "full": [],
    "no_mirror_reflection": ["--disable_mirror_reflection"],
    "no_light_probe": ["--disable_light_probe", "--light_params_lr", "0.0"],
    "no_depth_filter": ["--disable_depth_filter", "--lambda_hit_normal_render_depth", "0.0"],
    "no_relocation": ["--disable_relocation", "--relocate_until_iter", "0"],
    "no_prior": ["--disable_normal_prior", "--normal_prior", "0", "--normal_prior_end", "0"],
    "mirror_only": [
        "--disable_light_probe",
        "--disable_depth_filter",
        "--disable_relocation",
        "--disable_normal_prior",
        "--normal_prior",
        "0",
        "--normal_prior_end",
        "0",
    ],
    "mirror_plus_light_probe": [
        "--disable_depth_filter",
        "--disable_relocation",
        "--disable_normal_prior",
        "--normal_prior",
        "0",
        "--normal_prior_end",
        "0",
    ],
    "mirror_plus_light_probe_depth": [
        "--disable_relocation",
        "--disable_normal_prior",
        "--normal_prior",
        "0",
        "--normal_prior_end",
        "0",
    ],
}


def write_csv_row(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def file_size_mb(path):
    path = Path(path)
    return path.stat().st_size / (1024.0 * 1024.0) if path.exists() else None


def poll_gpu_memory(stop_event, sample_interval):
    peak = {"memory_mb": None}
    while not stop_event.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            vals = [int(x.strip()) for x in out.splitlines() if x.strip()]
            if vals:
                peak["memory_mb"] = max(max(vals), peak["memory_mb"] or 0)
        except Exception:
            pass
        stop_event.wait(sample_interval)
    return peak


def run_and_profile(cmd, log_path, cwd, env, sample_interval):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stop_event = threading.Event()
    peak = {"memory_mb": None}

    def poller():
        peak.update(poll_gpu_memory(stop_event, sample_interval))

    thread = threading.Thread(target=poller, daemon=True)
    thread.start()
    start = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter() - start
    stop_event.set()
    thread.join(timeout=2)
    return proc.returncode, elapsed, peak["memory_mb"]


def build_train_cmd(args, variant_name, model_path):
    cmd = [
        args.python,
        args.train_script,
        "-s",
        args.source,
        "--eval",
        "-m",
        str(model_path),
        "--iterations",
        str(args.iterations),
        "--save_iterations",
        str(args.iterations),
        "--checkpoint_iterations",
        str(args.iterations),
        "--test_iterations",
        str(args.iterations),
    ]
    if args.resolution > 0:
        cmd += ["--resolution", str(args.resolution)]
    if args.white_background:
        cmd += ["--white_background"]
    if args.base_args:
        cmd += shlex.split(args.base_args)
    cmd += VARIANTS[variant_name]
    return cmd


def build_render_cmd(args, variant_name, model_path):
    script = Path(args.repo) / "tools" / "profile_glossysurfels.py"
    cmd = [
        args.python,
        str(script),
        "-m",
        str(model_path),
        "--iteration",
        str(args.render_iteration if args.render_iteration > 0 else args.iterations),
        "--render_fn",
        args.render_fn,
        "--variant",
        variant_name,
        "--profile_ray_tracing",
        "--profile_render_components",
        "--output_csv",
        str(Path(args.out_root) / "render_breakdown.csv"),
    ]
    if args.render_args:
        cmd += shlex.split(args.render_args)
    cmd += VARIANTS[variant_name]
    return cmd


def main():
    parser = ArgumentParser(description="Run component-wise training/rendering cost breakdown.")
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--train_script", default="train_glossysurfels.py")
    parser.add_argument("-s", "--source", required=True)
    parser.add_argument("--out_root", required=True)
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--resolution", type=int, default=-1)
    parser.add_argument("--white_background", action="store_true")
    parser.add_argument("--base_args", default="")
    parser.add_argument("--render_args", default="")
    parser.add_argument("--variants", nargs="+", default=["full", "mirror_only", "mirror_plus_light_probe", "mirror_plus_light_probe_depth", "no_relocation", "no_prior"])
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--sample_interval", type=float, default=1.0)
    parser.add_argument("--profile_render", action="store_true")
    parser.add_argument("--render_iteration", type=int, default=-1)
    parser.add_argument("--render_fn", default="gs")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    summary_csv = out_root / "training_breakdown.csv"
    summary_json = out_root / "training_breakdown.jsonl"

    env = os.environ.copy()
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu

    for variant_name in args.variants:
        if variant_name not in VARIANTS:
            raise ValueError(f"Unknown variant {variant_name}. Available: {sorted(VARIANTS)}")

        model_path = out_root / variant_name
        train_cmd = build_train_cmd(args, variant_name, model_path)
        print("TRAIN:", " ".join(shlex.quote(x) for x in train_cmd))

        if args.dry_run:
            continue

        code, train_seconds, peak_mb = run_and_profile(
            train_cmd,
            out_root / f"{variant_name}_train.log",
            repo,
            env,
            args.sample_interval,
        )

        row = {
            "variant": variant_name,
            "returncode": code,
            "train_seconds": train_seconds,
            "train_hours": train_seconds / 3600.0,
            "peak_gpu_memory_mb": peak_mb,
            "model_path": str(model_path),
            "point_cloud_mb": file_size_mb(model_path / "point_cloud" / f"iteration_{args.iterations}" / "point_cloud.ply"),
            "checkpoint_mb": file_size_mb(model_path / f"chkpnt{args.iterations}.pth"),
        }
        write_csv_row(summary_csv, row)
        with summary_json.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row, indent=2))

        if args.profile_render and code == 0:
            render_cmd = build_render_cmd(args, variant_name, model_path)
            print("RENDER:", " ".join(shlex.quote(x) for x in render_cmd))
            subprocess.run(render_cmd, cwd=repo, env=env, check=False)


if __name__ == "__main__":
    main()
