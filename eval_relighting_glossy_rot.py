import json
import sys
import os

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

from gaussian_renderer import render_glossysurfels_relight
import numpy as np
import torch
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
warnings.filterwarnings("ignore")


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
    parser.add_argument("--envmap_dir", help="Directory containing corridor.exr, golf.exr and neon.exr")
    parser.add_argument("--yaw_degrees", type=float, default=90.0)
    args = parser.parse_args(sys.argv[1:])
    if not args.source_path or not args.extra or not args.start_checkpoint:
        parser.error("--source_path, --extra and --start_checkpoint are required")
    envmap_dir = args.envmap_dir or args.source_path

    dataset = model.extract(args)
    pipe = pipeline.extract(args)
    opt = op.extract(args)
    opt.indirect = 1
    # load gaussians
    gaussians = GlossySurfelsModel(model.sh_degree)
    gaussians.init_envmap(dataset)

    (model_params, first_iter) = torch.load(args.start_checkpoint, weights_only=False)
    gaussians.restore(model_params)
    
    # gaussians.load_ply(args.start_checkpoint)
    # print(gaussians.get_xyz.shape)
    # gaussians.restore_light_mlp(args.model_path)

    gaussians.build_bvh()
    task_dict = {
        "corridor": {
            "capture_list": ["render", "render_env"],
            "envmap_path": os.path.join(envmap_dir, "corridor.exr"),
        },
        "golf": {
            "capture_list": ["render", "render_env"],
            "envmap_path": os.path.join(envmap_dir, "golf.exr"),
        },
        "neon": {
            "capture_list": ["render", "render_env"],
            "envmap_path": os.path.join(envmap_dir, "neon.exr"),
        }
    }
    for task in task_dict.values():
        if not os.path.isfile(task["envmap_path"]):
            parser.error(f'Missing environment map: {task["envmap_path"]}')
    grandparent_dir = os.path.dirname(os.path.abspath(args.start_checkpoint))
    results_dir = os.path.join(grandparent_dir, "test_rli" + (f"/{args.extra}" if len(args.extra)>0 else ""))
    os.makedirs(results_dir, exist_ok=True)
    env_dict = gaussians.render_env_map_1()

    grid = [
        env_dict["env1"].permute(2, 0, 1),
        env_dict["env2"].permute(2, 0, 1),
    ]
    grid = make_grid(grid, nrow=1, padding=10)
    save_image(grid, os.path.join(results_dir, f"env_orig.png"))
    results_dict = {}
    for task_name in task_dict:
        source_path = args.source_path + '/' + args.extra + '_' + task_name + '_blender'
        # deal with each item
        test_transforms_file = os.path.join(source_path, "transforms_test.json")
        contents = load_json_config(test_transforms_file)

        fovx = contents["camera_angle_x"]
        frames = contents["frames"]


        bg = 0
        background = torch.tensor([bg, bg, bg], dtype=torch.float32, device="cuda")
        results_dict[task_name] = {}
        task_dir = os.path.join(results_dir, task_name)
        os.makedirs(task_dir, exist_ok=True)
        gaussians.env_map_1 = EnvLightMip(path=task_dict[task_name]["envmap_path"], device='cuda', max_res=1024, min_roughness=args.envmap_min_roughness, max_roughness=args.envmap_max_roughness).cuda()
        #gaussians.env_map.load(path=task_dict[task_name]["envmap_path"])



        yaw_deg = args.yaw_degrees
        yaw_rad = torch.deg2rad(torch.tensor(yaw_deg)).item()
        transform = create_yaw_rotation_matrix(yaw_rad, device="cuda")
        gaussians.env_map_1.set_transform(transform)
        
        gaussians.env_map_1.build_mips()
        
        ###输出贴图###
        env_dict = gaussians.render_env_map_1()

        grid = [
            env_dict["env1"].permute(2, 0, 1),
            env_dict["env2"].permute(2, 0, 1),
        ]
        grid = make_grid(grid, nrow=1, padding=10)
        save_image(grid, os.path.join(task_dir, f"env.png"))
        
        psnr_pbr = 0.0
        ssim_pbr = 0.0
        lpips_pbr = 0.0
        
        capture_list = task_dict[task_name]["capture_list"]
        if not args.no_save:
            for capture_type in capture_list:
                capture_type_dir = os.path.join(task_dir, capture_type)
                os.makedirs(capture_type_dir, exist_ok=True)

            os.makedirs(os.path.join(task_dir, "gt"), exist_ok=True)
            os.makedirs(os.path.join(task_dir, "gt_env"), exist_ok=True)
            
        envname = os.path.splitext(os.path.basename(task_dict[task_name]["envmap_path"]))[0]

        # probe_info = bake_probes(args.irradiance_res, args.bound, gaussians, pipe)

        render_kwargs = {
            "pc": gaussians,
            "pipe": pipe,
            "bg_color": background,
            "srgb": opt.srgb, 
            "opt":opt
        }

        num_frames = len(frames)
        center = np.array([0.0, 0.0, 0.0])
        radius = 5.0
        elev_deg = 30.0
        elev_rad = math.radians(elev_deg)

        for idx, frame in enumerate(tqdm(frames, leave=False)):
            image_path = os.path.join(source_path, "rgb/" + str(idx) + ".png")

            theta = 2 * math.pi * idx / num_frames  # azimuth

            # Y-up 球坐标
            cam_x = center[0] + radius * math.cos(elev_rad) * math.cos(theta)
            cam_y = center[1] + radius * math.sin(elev_rad)  # <-- Y is height
            cam_z = center[2] + radius * math.cos(elev_rad) * math.sin(theta)
            cam_pos = np.array([cam_x, cam_y, cam_z])

            # Forward: from camera to center
            forward = center - cam_pos
            forward /= np.linalg.norm(forward)

            # World up (Z-up)
            world_up = np.array([0.0, 1.0, 0.0])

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

            image_rgba = load_img_rgb(image_path)
            image = image_rgba[..., :3]
            # mask = image_rgba[..., 3:]
            gt_image = torch.from_numpy(image).permute(2, 0, 1).float().cuda()
            # mask = torch.from_numpy(mask).permute(2, 0, 1).float().cuda()
            # gt_image = gt_image * mask

            H = image.shape[0]
            W = image.shape[1]
            fovy = focal2fov(fov2focal(fovx, W), H)

            custom_cam = Camera(colmap_id=0, R=R, T=T,
                                FoVx=fovx, FoVy=fovy,
                                image=torch.zeros(3, H, W), gt_alpha_mask=None, image_name=None, uid=0)

            with torch.no_grad():
                gaussians.env_map_1.build_mips()
                render_pkg = render_glossysurfels_relight(viewpoint_camera=custom_cam, **render_kwargs)

            # image = render_pkg["render"] * mask + (1 - mask) * bg
            image = render_pkg["render"]
            gt_image_env = gt_image
            
            if not args.no_save:
                save_image(gt_image, os.path.join(task_dir, "gt", f"{idx}.png"))
                # save_image(gt_image_env, os.path.join(task_dir, "gt_env", f"{idx}.png"))
                for capture_type in capture_list:
                    save_image(image, os.path.join(task_dir, '{0:05d}'.format(idx) + ".png"))
                    # save_image(render_pkg[capture_type], os.path.join(task_dir, capture_type, f"{idx}.png"))
            
            with torch.no_grad():
                psnr_pbr += psnr(image, gt_image).mean().double().item()
                ssim_pbr += ssim(image, gt_image).mean().double().item()
                if not args.no_lpips:
                    lpips_pbr += lpips(image, gt_image, net_type='vgg').mean().double().item()
                    
            # tqdm.write(f"AVG PBR PSNR: {psnr_pbr / (idx + 1): .4f}")
        psnr_pbr /= len(frames)
        ssim_pbr /= len(frames)
        lpips_pbr = None if args.no_lpips else lpips_pbr / len(frames)
        
        results_dict[task_name]["psnr_pbr"] = psnr_pbr
        results_dict[task_name]["ssim_pbr"] = ssim_pbr
        results_dict[task_name]["lpips_pbr"] = lpips_pbr

        lpips_display = "skipped" if lpips_pbr is None else f"{lpips_pbr:.4f}"
        print(f"\nEvaluating {task_name}: PSNR_PBR {psnr_pbr:.4f} SSIM_PBR {ssim_pbr:.4f} LPIPS_PBR {lpips_display}")

    task_names = list(task_dict.keys())
    results_dict["psnr_pbr_avg"] = np.mean([results_dict[task_name]["psnr_pbr"] for task_name in task_names])
    results_dict["ssim_pbr_avg"] = np.mean([results_dict[task_name]["ssim_pbr"] for task_name in task_names])
    results_dict["lpips_pbr_avg"] = (
        None if args.no_lpips else float(np.mean([results_dict[name]["lpips_pbr"] for name in task_names]))
    )
    lpips_avg = results_dict["lpips_pbr_avg"]
    lpips_display = "skipped" if lpips_avg is None else f"{lpips_avg:.4f}"
    print(f'\nEvaluating AVG: PSNR_PBR {results_dict["psnr_pbr_avg"]:.4f} '
          f'SSIM_PBR {results_dict["ssim_pbr_avg"]:.4f} LPIPS_PBR {lpips_display}')
    with open(os.path.join(results_dir, "relighting_results.json"), "w") as f:
        json.dump(results_dict, f, indent=4)
    print("Results saved to", os.path.join(results_dir, "relighting_results.json"))