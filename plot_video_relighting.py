import json
import sys
import os

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

from gaussian_renderer import render_glossysurfels, render_sh_initialization, render_glossysurfels_relight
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
import os
from pathlib import Path
import cv2
warnings.filterwarnings("ignore")
import glob

def load_json_config(json_file):
    if not os.path.exists(json_file):
        return None

    with open(json_file, 'r', encoding='UTF-8') as f:
        load_dict = json.load(f)

    return load_dict

def create_yaw_rotation_matrix(yaw_radians, device="cuda"):
    c = torch.cos(torch.tensor(yaw_radians, dtype=torch.float32, device=device))
    s = torch.sin(torch.tensor(yaw_radians, dtype=torch.float32, device=device))
    return torch.tensor([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c]
    ], dtype=torch.float32, device=device)
def sort_cameras_by_orbit(cameras):
    """
    cameras: List[Camera]
    return: sorted indices
    """
    # 1. collect camera centers
    centers = []
    for cam in cameras:
        c = cam.camera_center.detach().cpu().numpy()  # (3,)
        centers.append(c)
    centers = np.stack(centers, axis=0)  # (N,3)

    # 2. PCA to get dominant plane
    mean = centers.mean(axis=0, keepdims=True)
    X = centers - mean
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    e1, e2 = Vt[0], Vt[1]  # plane basis

    # 3. project to 2D & compute angles
    x = X @ e1
    y = X @ e2
    angles = np.arctan2(y, x)  # [-pi, pi]

    # 4. sort by angle
    order = np.argsort(angles)

    return order, angles


def to_cv_u8_bgr(img: torch.Tensor) -> np.ndarray:
    """
    img: torch tensor, (3,H,W) or (1,3,H,W) or (H,W,3), range [0,1] or [0,255]
    return: uint8 BGR (H,W,3)
    """
    x = img.detach()
    if x.ndim == 4 and x.shape[0] == 1:
        x = x[0]
    x = x.float().cpu()
    x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)

    # CHW -> HWC
    if x.ndim == 3 and x.shape[0] in (3, 4):
        x = x[:3].permute(1, 2, 0)

    arr = x.numpy()

    # float -> uint8
    mx = float(np.max(arr))
    if mx <= 1.0 + 1e-6:
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255.0 + 0.5).astype(np.uint8)
    else:
        arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)

    # RGB -> BGR
    arr = arr[..., ::-1].copy()
    return arr

def open_video_writer(out_path: str, fps: int, frame_bgr_u8: np.ndarray) -> cv2.VideoWriter:
    h, w = frame_bgr_u8.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # 兼容性好
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    if not writer.isOpened():
        # 兜底：用 avi 更稳
        out_path_avi = os.path.splitext(out_path)[0] + ".avi"
        fourcc2 = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(out_path_avi, fourcc2, fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError("cv2.VideoWriter failed to open (mp4/avi both). Check ffmpeg/opencv build.")
        print(f"[Warn] mp4 writer failed, fallback to AVI: {out_path_avi}")
    return writer

import numpy as np
import torch
import torch.nn.functional as F
import math

def _normalize_np(v, eps=1e-9):
    n = np.linalg.norm(v)
    return v / (n + eps)

def estimate_center_radius_from_xyz(xyz: torch.Tensor, radius_scale=5.0, q=0.90):
    xyz_np = xyz.detach().cpu().numpy()
    center = xyz_np.mean(axis=0).astype(np.float32)
    d = np.linalg.norm(xyz_np - center[None, :], axis=1)
    radius = float(np.quantile(d, q) + 1e-6) * float(radius_scale)
    return center, radius

def orbit_positions_zup(center, radius, num_views=180, elev_deg=30.0, start_deg=0.0):
    """
    世界坐标固定(Z-up)，相机中心绕Z轴转一圈（侧上方：elev_deg>0）
    """
    center = center.astype(np.float32)
    elev = math.radians(elev_deg)
    thetas = np.linspace(0, 2*np.pi, num_views, endpoint=False).astype(np.float32)
    thetas += np.deg2rad(start_deg).astype(np.float32)

    pos = []
    for th in thetas:
        th = float(th)
        x = center[0] + radius * math.cos(elev) * math.cos(th)
        y = center[1] + radius * math.cos(elev) * math.sin(th)
        z = center[2] + radius * math.sin(elev)
        pos.append(np.array([x, y, z], dtype=np.float32))
    return pos

def c2w_lookat_turntable_ydown(cam_pos, target, up_world=np.array([0,0,1], np.float32)):
    """
    生成 c2w（camera->world），并且符合你 Camera rays 的约定：
    +X right, +Y down, +Z forward
    """
    cam_pos = cam_pos.astype(np.float32)
    target  = target.astype(np.float32)
    up_world = up_world.astype(np.float32)

    forward = _normalize_np(target - cam_pos)  # +Z forward (world)

    # ✅ 正确右手系：right = up × forward
    right = np.cross(up_world, forward)
    if np.linalg.norm(right) < 1e-6:
        up_alt = np.array([0,1,0], dtype=np.float32)
        right = np.cross(up_alt, forward)
    right = _normalize_np(right)

    up = _normalize_np(np.cross(forward, right))
    down = -up  # +Y down

    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = right
    c2w[:3, 1] = down
    c2w[:3, 2] = forward
    c2w[:3, 3] = cam_pos
    return c2w

def _recompute_rays_for_camera(cam):
    """
    复用你 Camera.__init__ 的逻辑重算 rays，确保 render 用到的新外参
    """
    H, W = cam.image_height, cam.image_width
    device = cam.data_device

    v, u = torch.meshgrid(torch.arange(H, device=device),
                          torch.arange(W, device=device), indexing="ij")
    focal_x = W / (2 * np.tan(cam.FoVx * 0.5))
    focal_y = H / (2 * np.tan(cam.FoVy * 0.5))

    rays_d_camera = torch.stack([
        (u - W / 2 + 0.5) / focal_x,
        (v - H / 2 + 0.5) / focal_y,
        torch.ones_like(u)
    ], dim=-1).reshape(-1, 3)

    # 注意：cam.world_view_transform 存的是 getWorld2View2(...).T
    # 其中 [:3,:3] 实际相当于 w2c^T 的旋转部分
    R_w2c_T = cam.world_view_transform[:3, :3]
    rays_d = rays_d_camera @ R_w2c_T.T  # 与你类里一致

    cam.rays_d_unnormalized = rays_d
    cam.rays_d = F.normalize(rays_d, dim=-1)
    cam.rays_o = cam.camera_center[None].expand_as(cam.rays_d)

    cam.rays_d_hw = cam.rays_d.reshape(H, W, 3)
    cam.rays_d_hw_unnormalized = rays_d.reshape(H, W, 3)

def camera_from_w2c_override(CameraClass, ref_view, w2c: np.ndarray, uid: int, image_hw=None, data_device="cuda"):
    """
    关键点：不相信 R/T 的约定，直接把 w2c 写入 cam.world_view_transform（按你类的 transpose 规则）
    """
    H = ref_view.image_height if image_hw is None else int(image_hw[0])
    W = ref_view.image_width  if image_hw is None else int(image_hw[1])

    dummy_img = torch.zeros(3, H, W, dtype=torch.float32)

    cam = CameraClass(
        colmap_id=uid,
        R=np.eye(3, dtype=np.float32),
        T=np.zeros(3, dtype=np.float32),
        FoVx=ref_view.FoVx,
        FoVy=ref_view.FoVy,
        image=dummy_img,
        gt_alpha_mask=None,
        image_name=f"orbit_{uid:04d}",
        uid=uid,
        trans=ref_view.trans,
        scale=ref_view.scale,
        data_device=data_device,
        HWK=ref_view.HWK if hasattr(ref_view, "HWK") else None,
        mask=None,
        image_path=None
    )

    # ---- 强制写入外参（按你的 Camera 类：world_view_transform = w2c.T）----
    w2c_torch = torch.from_numpy(w2c).to(cam.data_device).float()
    cam.world_view_transform = w2c_torch.transpose(0, 1).contiguous()

    # 依赖项全部重算
    cam.c2w = cam.world_view_transform.transpose(0, 1).inverse()
    cam.camera_center = cam.world_view_transform.inverse()[3, :3]

    cam.full_proj_transform = (cam.world_view_transform.unsqueeze(0).bmm(cam.projection_matrix.unsqueeze(0))).squeeze(0)

    _recompute_rays_for_camera(cam)
    return cam

def orbit_positions_axis(center: np.ndarray,
                         radius: float,
                         num_views: int = 180,
                         elev_deg: float = 30.0,
                         start_deg: float = 0.0,
                         orbit_axis: str = "Z"):
    """
    世界坐标不变。
    orbit_axis: 绕哪个轴转一圈：'X'/'Y'/'Z'
    elev_deg: 沿世界Z轴抬高的角度（俯视/仰视），仍然用Z-up控制“侧上方”
    """
    center = center.astype(np.float32)
    elev = math.radians(elev_deg)
    thetas = np.linspace(0, 2*np.pi, num_views, endpoint=False).astype(np.float32)
    thetas += np.deg2rad(start_deg).astype(np.float32)

    r_plane = radius * math.cos(elev)      # 平面内半径
    z_lift  = radius * math.sin(elev)      # 沿世界Z抬高（保持“侧上方”语义）

    pos = []
    axis = orbit_axis.upper()
    for th in thetas:
        th = float(th)

        if axis == "Z":
            # 绕Z轴：XY平面转圈，Z抬高
            x = center[0] + r_plane * math.cos(th)
            y = center[1] + r_plane * math.sin(th)
            z = center[2] + z_lift

        elif axis == "Y":
            # ✅ 绕Y轴：XZ平面转圈，Z抬高（世界Z-up）
            x = center[0] + r_plane * math.cos(th)
            y = center[1]                         # 绕Y轴 => y保持不变
            z = center[2] + r_plane * math.sin(th) + z_lift

        elif axis == "X":
            # 绕X轴：YZ平面转圈，Z抬高（世界Z-up）
            x = center[0]                         # 绕X轴 => x保持不变
            y = center[1] + r_plane * math.cos(th)
            z = center[2] + r_plane * math.sin(th) + z_lift

        else:
            raise ValueError(f"orbit_axis must be 'X'/'Y'/'Z', got {orbit_axis}")

        pos.append(np.array([x, y, z], dtype=np.float32))
    return pos

def build_orbit_cameras_side_top(CameraClass, xyz, ref_view,
                                 num_views=180,
                                 elev_deg=30.0,
                                 radius_scale=5.0,
                                 start_deg=0.0,
                                 orbit_axis="Z",
                                 data_device="cuda"):
    """
    ✅ 世界坐标不变（Z-up）
    ✅ 相机中心绕物体一圈（侧上方：elev_deg 例如 30/45）
    ✅ 每帧相机都对准物体中心（look-at）
    ✅ 直接覆盖 w2c，避免 R/T 约定坑
    """
    center, radius = estimate_center_radius_from_xyz(xyz, radius_scale=radius_scale, q=0.90)
    positions = orbit_positions_axis(
        center, radius,
        num_views=num_views,
        elev_deg=elev_deg,
        start_deg=start_deg,
        orbit_axis=orbit_axis
    )


    cams = []
    for i, cam_pos in enumerate(positions):
        c2w = c2w_lookat_turntable_ydown(cam_pos, center, up_world=np.array([0,0,1], np.float32))
        w2c = np.linalg.inv(c2w).astype(np.float32)
        cams.append(camera_from_w2c_override(CameraClass, ref_view, w2c, uid=i, data_device=data_device))

    # sanity：前两帧中心必须不同
    print("[sanity] cam0 center:", cams[0].camera_center.detach().cpu().numpy())
    print("[sanity] cam1 center:", cams[1].camera_center.detach().cpu().numpy())
    print("[sanity] object center:", center, "radius:", radius)
    return cams, center, radius



if __name__ == '__main__':
    # Set up command line argument parser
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
    # load gaussians
    gaussians = GlossySurfelsModel(model.sh_degree)
    gaussians.init_envmap(dataset)

    # gaussians.load_ply(args.start_checkpoint)
    # print(gaussians.get_xyz.shape)
    # gaussians.restore_light_mlp(args.model_path)
    bg = 0
    background = torch.tensor([bg, bg, bg], dtype=torch.float32, device="cuda")
    scene = Scene(dataset, gaussians) 
    (model_params, first_iter) = torch.load(args.start_checkpoint, weights_only=False)
    gaussians.restore(model_params)
    gaussians.build_bvh()
    gaussExtractor = GaussianExtractor(gaussians, render_glossysurfels, pipe, bg_color=background) 
    
    task_dict = {
        "corridor": {
            "capture_list": ["render", "render_env"],
            "envmap_path": "/root/autodl-fs/relight_gt/corridor.exr",
        },
        "golf": {
            "capture_list": ["render", "render_env"],
            "envmap_path": "/root/autodl-fs/relight_gt/golf.exr",
        },
        "neon": {
            "capture_list": ["render", "render_env"],
            "envmap_path": "/root/autodl-fs/relight_gt/neon.exr",
        }
    }    

    results_dict = {}

    grandparent_dir = os.path.dirname(os.path.abspath(args.start_checkpoint))
    results_dir = os.path.join(grandparent_dir, "test_light" + (f"/{args.extra}_video" if len(args.extra)>0 else ""))
    os.makedirs(results_dir, exist_ok=True)
    full_cmd = f"python {' '.join(sys.argv)}"
    print("Command: " + full_cmd)
    with open(os.path.join(results_dir, "cmd.txt"), 'w') as cmd_f:
        cmd_f.write(full_cmd)
    
    # task_dir = os.path.join(results_dir, "mesh")
    # os.makedirs(task_dir, exist_ok=True)


    psnr_pbr = 0.0
    ssim_pbr = 0.0
    lpips_pbr = 0.0

    views = scene.getTrainCameras()
    # views = scene.getTestCameras()
    render_kwargs = {
        "pc": gaussians,
        "pipe": pipe,
        "bg_color": background,
        "srgb": opt.srgb, 
        "opt":opt
        # "base_color_scale": base_color_scale,
        # "irradiance_info": probe_info,
    }
    
    # order, _ = sort_cameras_by_orbit(views)
    # sorted_cameras = [views[i] for i in order]
    num_frames = 180
    fps = 30
    center = np.array([0.0, 0.0, 0.0])
    radius = 5.0
    elev_deg = 30.0
    elev_rad = math.radians(elev_deg)
    w = views[0].image_width
    h = views[0].image_height
    fovx = views[0].FoVx
    
    for task_name in task_dict:
    
        task_dir = os.path.join(results_dir, task_name)
        os.makedirs(task_dir, exist_ok=True)
        gaussians.env_map_1 = EnvLightMip(path=task_dict[task_name]["envmap_path"], device='cuda', max_res=1024, min_roughness=args.envmap_min_roughness, max_roughness=args.envmap_max_roughness).cuda()
        #gaussians.env_map.load(path=task_dict[task_name]["envmap_path"])



        yaw_deg = 90.0  # 你可以从配置读取
        yaw_rad = torch.deg2rad(torch.tensor(yaw_deg)).item()
        transform = create_yaw_rotation_matrix(yaw_rad, device="cuda")
        gaussians.env_map_1.set_transform(transform)

        gaussians.env_map_1.build_mips()
        for idx in range(num_frames):
            # image_path = os.path.join(args.source_path, "rgb/" + str(idx) + ".png")

            theta = 2 * math.pi * idx / num_frames  # azimuth

    #         # Y-up 球坐标
            cam_x = center[0] + radius * math.cos(elev_rad) * math.cos(theta)
            cam_y = center[1] + radius * math.sin(elev_rad)  # <-- Y is height
            cam_z = center[2] + radius * math.cos(elev_rad) * math.sin(theta)
            cam_pos = np.array([cam_x, cam_y, cam_z])

            # Forward: from camera to center
            forward = center - cam_pos
            forward /= np.linalg.norm(forward)

            # World up (Z-up)
            world_up = np.array([0.0, 1.0, 0.0])

                    # Z-up 球坐标：绕 Z 轴转
    #         cam_x = center[0] + radius * math.cos(elev_rad) * math.cos(theta)
    #         cam_y = center[1] + radius * math.cos(elev_rad) * math.sin(theta)
    #         cam_z = center[2] + radius * math.sin(elev_rad)  # <-- Z is height

    #         cam_pos = np.array([cam_x, cam_y, cam_z])
    #         # Forward: from camera to center
    #         forward = center - cam_pos
    #         forward /= np.linalg.norm(forward)
    #         world_up = np.array([0.0, 0.0, 1.0])  # Z-up



            # Compute orthonormal basis (OpenGL convention: Y-up, -Z = view direction)
            right = np.cross(world_up, forward)
            right /= np.linalg.norm(right)

            up = np.cross(forward, right)
            up /= np.linalg.norm(up)

            # Build c2w: [right, up, -forward, cam_pos]
            c2w = np.eye(4, dtype=np.float32)
            c2w[:3, 0] = right
            c2w[:3, 1] = up
            c2w[:3, 2] = -forward  # OpenGL: camera looks along -Z
            c2w[:3, 3] = cam_pos
            # ===================================================

            # Convert from OpenGL/Blender (Y-up, Z-back) to COLMAP (Y-down, Z-forward)
            c2w[:3, 1:3] *= -1

            # Get world-to-camera
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3, :3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            # image_rgba = load_img_rgb(image_path)
            # image = image_rgba[..., :3]
            # # mask = image_rgba[..., 3:]
            # gt_image = torch.from_numpy(image).permute(2, 0, 1).float().cuda()
            # mask = torch.from_numpy(mask).permute(2, 0, 1).float().cuda()
            # gt_image = gt_image * mask

            fovy = focal2fov(fov2focal(fovx, w), h)

            custom_cam = Camera(colmap_id=0, R=R, T=T,
                                FoVx=fovx, FoVy=fovy,
                                image=torch.zeros(3, h, w), gt_alpha_mask=None, image_name=None, uid=0)
            


            with torch.no_grad():
                # for i, viewpoint_cam in tqdm(enumerate(cams), desc="reconstruct radiance fields"):
                    gaussians.env_map_1.build_mips()
                    render_pkg = render_glossysurfels_relight(viewpoint_camera=custom_cam, **render_kwargs)
                    rgb = render_pkg["render"]
                    indirect = render_pkg["indirect_color"]
                    depth = render_pkg["surf_depth"]
                    normal = render_pkg["rend_normal"] * 0.5 + 0.5
                    indirect = render_pkg["indirect_light"]
                    indirect_color = render_pkg["indirect_color"]
                    diffuse = render_pkg["diffuse_map"]
                    specular = render_pkg["specular_map"]
                    visibility = render_pkg["visibility"]
                    hit_normal = render_pkg["hit_normal"] * 0.5 + 0.5
                    save_image(rgb, os.path.join(task_dir, f"relight_{idx:06d}.png"))
                    # frame = to_cv_u8_bgr(rgb)
                    # save_image(normal, os.path.join(results_dir, f"normal_{idx:06d}.png"))
                    # save_image(indirect, os.path.join(results_dir, f"indirect{i}.png"))
                    # save_image(indirect_color, os.path.join(results_dir, f"indirect_color{i}.png"))
                    # save_image(diffuse, os.path.join(results_dir, f"diffuse{i}.png"))
                    # save_image(specular, os.path.join(results_dir, f"specular{i}.png"))
                    # save_image(visibility, os.path.join(results_dir, f"visibility{i}.png"))
                    # save_image(hit_normal, os.path.join(results_dir, f"hit_normal{i}.png"))
                    # save_image(indirect, os.path.join(results_dir, f"indirect{i}.png"))


        # ========== loop 结束后：合成视频 ==========
        pattern = os.path.join(task_dir, "relight_*.png")
        frame_paths = sorted(glob.glob(pattern))  # 依赖补零命名保证顺序正确

        if len(frame_paths) == 0:
            raise RuntimeError(f"No frames found: {pattern}")

        # 读第一帧确定分辨率
        first = cv2.imread(frame_paths[0], cv2.IMREAD_COLOR)
        if first is None:
            raise RuntimeError(f"Failed to read first frame: {frame_paths[0]}")
        h0, w0 = first.shape[:2]

        out_path = os.path.join(task_dir, "orbit_rgb.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w0, h0))
        if not writer.isOpened():
            # 兜底：avi
            out_path = os.path.join(task_dir, "orbit_rgb.avi")
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            writer = cv2.VideoWriter(out_path, fourcc, fps, (w0, h0))
            if not writer.isOpened():
                raise RuntimeError("cv2.VideoWriter failed to open (mp4/avi both).")

        for p in frame_paths:
            frame = cv2.imread(p, cv2.IMREAD_COLOR)  # BGR uint8
            if frame is None:
                print(f"[Warn] skip unreadable frame: {p}")
                continue
            h, w = frame.shape[:2]
            if (w, h) != (w0, h0):
                frame = cv2.resize(frame, (w0, h0), interpolation=cv2.INTER_AREA)
            writer.write(frame)

        writer.release()
        print(f"[OK] video saved to: {out_path}")

    
    
    # write_video_from_sorted_cameras(
    #     sorted_cameras,
    #     image_dir=results_dir,
    #     output_path=os.path.join(results_dir, f"orbit.mp4"),
    #     fps=30,
    # )