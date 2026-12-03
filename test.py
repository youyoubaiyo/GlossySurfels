import json
import sys
import os

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

from gaussian_renderer import render_glossysurfels, render_sh_initialization
import numpy as np
import torch
from scene import Scene
from scene import GlossySurfelsModel
from argparse import ArgumentParser
from arguments.glossysurfels import ModelParams, PipelineParams, OptimizationParams
from scene.cameras import Camera
from scene.light import EnvMap, EnvLightMip
from utils.graphics_utils import focal2fov, fov2focal, rgb_to_srgb, srgb_to_rgb
from utils.system_utils import searchForMaxIteration
from torchvision.utils import save_image, make_grid
from tqdm import tqdm
from lpipsPyTorch import lpips
from utils.loss_utils import ssim
from utils.image_utils import psnr
from utils.system_utils import Timing
from scene.dataset_readers import load_img_rgb
import warnings
import math
from utils.mesh_utils import GaussianExtractor, post_process_mesh
import open3d as o3d
import cv2

warnings.filterwarnings("ignore")


def _normalize(v, eps=1e-9):
    n = np.linalg.norm(v)
    return v / (n + eps)


def orbit_positions_y_up(center: np.ndarray,
                         radius: float,
                         num_views: int = 180,
                         elev_deg: float = 30.0,
                         start_deg: float = 0.0):
    """
    Y-up world: rotate around Y axis.
    Camera moves on a horizontal circle (XZ plane) at fixed height.
    """
    center = center.astype(np.float32)
    elev = math.radians(elev_deg)

    thetas = np.linspace(0, 2 * np.pi, num_views, endpoint=False).astype(np.float32)
    thetas += np.deg2rad(start_deg).astype(np.float32)

    pos = []
    for th in thetas:
        x = center[0] + radius * math.cos(elev) * math.cos(float(th))
        z = center[2] + radius * math.cos(elev) * math.sin(float(th))
        y = center[1] + radius * math.sin(elev)  # height controlled by elevation
        pos.append(np.array([x, y, z], dtype=np.float32))
    return pos


def look_at_c2w_turntable_y_up(cam_pos: np.ndarray,
                               target: np.ndarray,
                               up_world: np.ndarray = np.array([0, 1, 0], dtype=np.float32)) -> np.ndarray:
    """
    Build camera-to-world matrix in Y-up world.
    Camera convention: +X right, +Y up, +Z forward (OpenGL style).
    """
    cam_pos = cam_pos.astype(np.float32)
    target = target.astype(np.float32)
    up_world = up_world.astype(np.float32)

    forward = _normalize(target - cam_pos)  # +Z points toward target

    right = np.cross(forward, up_world)
    if np.linalg.norm(right) < 1e-6:
        # Degenerate case: look straight up/down → use fallback right vector
        right = np.array([1, 0, 0], dtype=np.float32)
    right = _normalize(right)

    up = _normalize(np.cross(right, forward))

    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = forward
    c2w[:3, 3] = cam_pos
    return c2w


def estimate_center_radius_from_xyz(xyz, radius_scale=5.0, q=0.90):
    if torch.is_tensor(xyz):
        xyz_np = xyz.detach().cpu().numpy()
    else:
        xyz_np = np.asarray(xyz)
    center = xyz_np.mean(axis=0).astype(np.float32)
    d = np.linalg.norm(xyz_np - center[None, :], axis=1)
    radius = float(np.quantile(d, q) + 1e-6) * float(radius_scale)
    return center, radius


def build_orbit_cameras_yup_lookcenter(CameraClass,
                                       xyz,
                                       ref_view,
                                       num_views=180,
                                       image_hw=(512, 512),
                                       fov_deg=60.0,
                                       elev_deg=30.0,
                                       radius_scale=5.0,
                                       start_deg=0.0,
                                       data_device="cuda"):
    """
    Generate orbit cameras in Y-up coordinate system.
    Cameras rotate around Y-axis and always look at the object center.
    """
    center, radius = estimate_center_radius_from_xyz(xyz, radius_scale=radius_scale, q=0.90)
    positions = orbit_positions_y_up(center, radius, num_views=num_views, elev_deg=elev_deg, start_deg=start_deg)

    H, W = int(image_hw[0]), int(image_hw[1])
    FoVx = math.radians(fov_deg)
    FoVy = math.radians(fov_deg)
    dummy_img = torch.zeros(3, H, W, dtype=torch.float32)

    trans = ref_view.trans if ref_view is not None else np.array([0.0, 0.0, 0.0], dtype=np.float32)
    scale = ref_view.scale if ref_view is not None else 1.0

    cams = []
    prev_right = None

    for i, cam_pos in enumerate(positions):
        c2w = look_at_c2w_turntable_y_up(cam_pos, center, up_world=np.array([0, 1, 0], dtype=np.float32))

        # Avoid sudden 180° roll flip
        right = c2w[:3, 0].copy()
        if prev_right is not None and np.dot(prev_right, right) < 0:
            c2w[:3, 0] *= -1
            c2w[:3, 1] *= -1
            right = c2w[:3, 0].copy()
        prev_right = right

        w2c = np.linalg.inv(c2w).astype(np.float32)
        R = w2c[:3, :3]
        T = w2c[:3, 3]

        cam = CameraClass(
            colmap_id=i,
            R=R,
            T=T,
            FoVx=FoVx,
            FoVy=FoVy,
            image=dummy_img,
            gt_alpha_mask=None,
            image_name=f"orbit_{i:04d}",
            uid=i,
            trans=trans,
            scale=scale,
            data_device=data_device,
            HWK=None,
            mask=None,
            image_path=None
        )
        cams.append(cam)

    return cams, center, radius


def to_cv_u8_bgr(img: torch.Tensor) -> np.ndarray:
    x = img.detach()
    if x.ndim == 4 and x.shape[0] == 1:
        x = x[0]
    x = x.float().cpu()
    x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)

    if x.ndim == 3 and x.shape[0] in (3, 4):
        x = x[:3].permute(1, 2, 0)

    arr = x.numpy()
    mx = float(np.max(arr))
    if mx <= 1.0 + 1e-6:
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255.0 + 0.5).astype(np.uint8)
    else:
        arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)

    arr = arr[..., ::-1].copy()  # RGB -> BGR
    return arr


if __name__ == '__main__':
    parser = ArgumentParser(description="Composition and Relighting for Relightable 3D Gaussian")
    model = ModelParams(parser)
    op = OptimizationParams(parser)
    pipeline = PipelineParams(parser)
    parser.add_argument('-bg', "--background_color", type=float, default=1,
                        help="If set, use it as background color")
    parser.add_argument("--albedo_rescale", default=0, type=int, help="0: no scale; 1: single channel scale; 2: three channel scale")
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--no_save", default=False, action='store_true')
    parser.add_argument("--no_lpips", default=False, action='store_true')
    parser.add_argument("-c", "--start_checkpoint", type=str, default=None)
    parser.add_argument("-e", "--extra", default='', type=str)
    args = parser.parse_args(sys.argv[1:])
    
    dataset = model.extract(args)
    pipe = pipeline.extract(args)
    opt = op.extract(args)
    opt.indirect = 1

    gaussians = GlossySurfelsModel(model.sh_degree)
    gaussians.init_envmap(dataset)

    bg = 0
    background = torch.tensor([bg, bg, bg], dtype=torch.float32, device="cuda")
    scene = Scene(dataset, gaussians)
    
    (model_params, first_iter) = torch.load(args.start_checkpoint, weights_only=False)
    gaussians.restore(model_params)
    gaussians.build_bvh()
    gaussExtractor = GaussianExtractor(gaussians, render_glossysurfels, pipe, bg_color=background)

    grandparent_dir = os.path.dirname(os.path.abspath(args.start_checkpoint))
    results_dir = os.path.join(grandparent_dir, "test_light" + (f"/{args.extra}" if len(args.extra) > 0 else ""))
    os.makedirs(results_dir, exist_ok=True)
    full_cmd = f"python {' '.join(sys.argv)}"
    print("Command: " + full_cmd)
    with open(os.path.join(results_dir, "cmd.txt"), 'w') as cmd_f:
        cmd_f.write(full_cmd)

    views = scene.getTrainCameras()
    fps = 30
    w = views[0].image_width
    h = views[0].image_height

    xyz = gaussians.get_xyz  # (N, 3) tensor

    # ✅ 使用 Y-up 轨道相机生成器
    cams, center, radius = build_orbit_cameras_yup_lookcenter(
        CameraClass=Camera,
        xyz=xyz,
        ref_view=views[0],
        num_views=180,
        image_hw=(h, w),
        fov_deg=60.0,
        elev_deg=0,          # ← 改为 0.0 可实现纯水平环绕
        radius_scale=5.0,
        start_deg=0.0,
        data_device="cuda"
    )
    print("Orbit center:", center, "radius:", radius)

    writer = None
    target_h, target_w = None, None

    with torch.no_grad():
        for i, viewpoint_cam in tqdm(enumerate(cams), desc="Rendering orbit views"):
            gaussians.env_map_1.build_mips()
            render_pkg = render_glossysurfels(viewpoint_camera=viewpoint_cam, pc=gaussians, pipe=pipe, bg_color=background, srgb=opt.srgb, opt=opt)
            rgb = render_pkg["render"]

            save_image(rgb, os.path.join(results_dir, f"rgb{i}.png"))
            frame = to_cv_u8_bgr(rgb)

            if writer is None:
                out_path = os.path.join(results_dir, "orbit.mp4")
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(out_path, fourcc, fps, (frame.shape[1], frame.shape[0]))
                if not writer.isOpened():
                    out_path = os.path.splitext(out_path)[0] + ".avi"
                    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"XVID"), fps, (frame.shape[1], frame.shape[0]))
                    print(f"[Warn] Fallback to AVI: {out_path}")
                target_h, target_w = frame.shape[0], frame.shape[1]

            # Ensure consistent size
            if frame.shape[:2] != (target_h, target_w):
                frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

            writer.write(frame)

    if writer:
        writer.release()

    print(f"✅ Orbit video saved to: {results_dir}")