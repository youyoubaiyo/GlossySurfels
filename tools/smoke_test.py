"""Generate a small Blender-format scene and exercise training and rendering."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw


def generate_scene(scene):
    scene.mkdir(parents=True)
    for split, offsets in (("train", (-0.12, 0.12)), ("test", (0.0,))):
        frames = []
        for index, x in enumerate(offsets):
            name = f"{split}_{index:02d}.png"
            image = Image.new("RGBA", (64, 64))
            center_x = 32 - round(x * 24)
            ImageDraw.Draw(image).ellipse((center_x - 14, 18, center_x + 14, 46),
                                         fill=(190, 95, 60, 255))
            image.save(scene / name)
            frames.append({
                "file_path": name,
                "transform_matrix": [
                    [1, 0, 0, x],
                    [0, 1, 0, 0],
                    [0, 0, 1, 3],
                    [0, 0, 0, 1],
                ],
            })
        data = {"camera_angle_x": 0.7, "frames": frames}
        (scene / f"transforms_{split}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

    points = [(0.13 * x, 0.13 * y) for x in range(-4, 5) for y in range(-4, 5)
              if x * x + y * y <= 16]
    with (scene / "points3d.ply").open("w", encoding="ascii") as ply:
        ply.write(f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n")
        for name in ("x", "y", "z", "nx", "ny", "nz"):
            ply.write(f"property float {name}\n")
        for name in ("red", "green", "blue"):
            ply.write(f"property uchar {name}\n")
        ply.write("end_header\n")
        for x, y in points:
            ply.write(f"{x} {y} 0 0 0 1 190 95 60\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", type=Path, required=True, help="New directory for the scene and outputs")
    parser.add_argument("--generate_only", action="store_true")
    args = parser.parse_args()
    work = args.work_dir.resolve()
    if work.exists():
        parser.error(f"Choose a new work directory: {work}")
    release = Path(__file__).resolve().parents[1]
    scene = work / "scene"
    model = work / "model"
    generate_scene(scene)
    if args.generate_only:
        print(f"Generated sample scene at {scene}")
        return

    def run(entry, *options):
        subprocess.run([sys.executable, str(release / entry), *map(str, options)],
                       cwd=release, check=True)

    run("train_glossysurfels.py", "-s", scene, "-m", model, "--iterations", 3,
        "--volume_render_until_iter", 1, "--gs_trace_iter", 1, "--envmap_resolution", 32)
    run("render_glossysurfels.py", "-s", scene, "-m", model, "--iteration", 3,
        "--eval", "--skip_train", "--no_lpips", "--render_keys", "render")
    for artifact in ("chkpnt3.pth", "point_cloud/iteration_3/point_cloud.ply",
                     "test/ours_3/render/00000.png", "test/nvs_results.json"):
        if not (model / artifact).is_file():
            raise RuntimeError(f"Missing smoke-test output: {artifact}")
    print(f"Training and held-out rendering completed at {model}")


if __name__ == "__main__":
    main()
