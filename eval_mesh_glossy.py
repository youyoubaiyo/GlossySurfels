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
import os
from pathlib import Path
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
    args = parser.parse_args(sys.argv[1:])
    if not args.source_path or not args.start_checkpoint:
        parser.error("--source_path and --start_checkpoint are required")
    dataset = model.extract(args)
    if not dataset.model_path:
        dataset.model_path = os.path.dirname(os.path.abspath(args.start_checkpoint))
    os.makedirs(dataset.model_path, exist_ok=True)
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
    with torch.no_grad():
        gaussians.get_envmap_1.build_mips()
    gaussians.build_bvh()
    gaussExtractor = GaussianExtractor(gaussians, render_glossysurfels, pipe, bg_color=background) 
    
        

    results_dict = {}

    grandparent_dir = os.path.dirname(os.path.abspath(args.start_checkpoint))
    results_dir = os.path.join(grandparent_dir, "test_mesh" + (f"/{args.extra}" if len(args.extra)>0 else ""))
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

    # views = scene.getTrainCameras()
    # render_kwargs = {
    #     "pc": gaussians,
    #     "pipe": pipe,
    #     "bg_color": background,
    #     "srgb": opt.srgb, 
    #     "opt":opt
    #     # "base_color_scale": base_color_scale,
    #     # "irradiance_info": probe_info,
    # }
    gaussExtractor.reconstruction(scene.getTrainCameras())
    with torch.no_grad():
        # for i, viewpoint_cam in tqdm(enumerate(views), desc="reconstruct radiance fields"):
        #     gaussians.env_map_1.build_mips()
        #     render_pkg = render_glossysurfels(viewpoint_camera=viewpoint_cam, **render_kwargs)
        #     rgb = render_pkg["render"]
        #     depth = render_pkg["surf_depth"]
        #     save_image(rgb, os.path.join("./test_mesh", f"rgb{i}.png"))
        #     gaussExtractor.rgbmaps.append(rgb.cpu())
        #     gaussExtractor.depthmaps.append(depth.cpu())
        # gaussExtractor.estimate_bounding_sphere()
        if 'ref_real' in dataset.source_path:
            mesh = gaussExtractor.extract_mesh_unbounded(resolution=opt.mesh_res)
        else:
            depth_trunc = (gaussExtractor.radius * 2.0) if opt.depth_trunc < 0  else opt.depth_trunc
            voxel_size = (depth_trunc / opt.mesh_res) if opt.voxel_size < 0 else opt.voxel_size
            sdf_trunc = 5.0 * voxel_size if opt.sdf_trunc < 0 else opt.sdf_trunc
            mesh = gaussExtractor.extract_mesh_bounded(voxel_size=voxel_size, sdf_trunc=sdf_trunc, depth_trunc=depth_trunc)
        mesh = post_process_mesh(mesh, cluster_to_keep=opt.num_cluster)
        o3d.io.write_triangle_mesh(os.path.join(results_dir, "tsdf_fusion.ply"), mesh,
                                       write_triangle_uvs=True, write_vertex_colors=True, write_vertex_normals=True)
