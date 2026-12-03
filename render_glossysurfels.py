#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import sys
from gaussian_renderer import render_glossysurfels
import numpy as np
import torch
from scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render_ir as render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments.glossysurfels import ModelParams, PipelineParams, OptimizationParams
from scene import GlossySurfelsModel
from scene.dataset_readers import load_img_rgb
from lpipsPyTorch import lpips
from utils.loss_utils import ssim
from utils.image_utils import psnr
import json
import time
from argparse import Namespace


def parse_args_with_cfg(parser):
    cmd_args = parser.parse_args(sys.argv[1:])
    cfg_args = Namespace()
    cfg_path = os.path.join(cmd_args.model_path, "cfg_args") if cmd_args.model_path else None

    if cfg_path:
        print("Looking for config file in", cfg_path)
        if os.path.exists(cfg_path):
            print("Config file found:", cfg_path)
            with open(cfg_path) as cfg_file:
                cfg_args = eval(cfg_file.read())

    explicit_dests = set()
    argv = sys.argv[1:]
    for action in parser._actions:
        for option in action.option_strings:
            if option in argv or any(arg.startswith(option + "=") for arg in argv):
                explicit_dests.add(action.dest)

    merged = vars(cmd_args).copy()
    merged.update(vars(cfg_args))
    for dest in explicit_dests:
        merged[dest] = getattr(cmd_args, dest)

    # These are render-only controls and are not expected in training cfg_args.
    for dest in ("skip_train", "skip_test", "no_save", "no_lpips", "render_keys", "iteration"):
        if hasattr(cmd_args, dest):
            merged[dest] = getattr(cmd_args, dest)
    return Namespace(**merged)

def prepare_output_image(out, key, render_pkg):
    out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
    if 'normal' in key:
        out = (out + 1) / 2
    if 'position' in key:
        out = (out + 1) / 2
    if out.shape[0] == 1:
        out = out.repeat(3, 1, 1)
    out = torch.clamp(out, 0.0, 1.0)

    alpha = render_pkg.get("rend_alpha")
    if alpha is not None and key != "render":
        if alpha.shape[0] == 1 and out.shape[0] == 3:
            alpha = alpha.repeat(3, 1, 1)
        out = out * torch.clamp(alpha, 0.0, 1.0)
    return out


def render_set(model_path, name, iteration, views, gaussians, pipeline, background, opt):
    if len(views) == 0:
        print(f"Skip {name}: no cameras to render.")
        return

    path_prefix = os.path.join(model_path, name, "ours_{}".format(iteration))
    gts_path = os.path.join(path_prefix, "gt")
    
    # keys = ["render", "render_env", "diffuse", "specular", "roughness", "base_color", "base_color_linear", "rend_alpha", "rend_normal", "visibility"]
    keys = args.render_keys
    
    makedirs(gts_path, exist_ok=True)
    for key in keys:
        makedirs(os.path.join(path_prefix, key), exist_ok=True)
    
    psnr_avg = 0.0
    ssim_avg = 0.0
    lpips_avg = 0.0
    timesum = 0
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        start_time = time.perf_counter()
        render_pkg = render_glossysurfels(view, gaussians, pipeline, background, srgb=opt.srgb, opt=opt)
        total_time = time.perf_counter() - start_time
        fps = 1 / total_time
        print(f"FPS: {fps:.2f}")
        timesum += total_time
        image = torch.clamp(render_pkg["render"], 0.0, 1.0)
        gt_image = torch.clamp(view.original_image.to("cuda"), 0.0, 1.0)
        
        psnr_avg += psnr(image, gt_image).mean().double().item()
        ssim_avg += ssim(image, gt_image).mean().double().item()
        if not args.no_lpips:
            lpips_avg += lpips(image, gt_image, net_type='vgg').mean().double().item()
        
        if args.no_save:
            continue
        
        torchvision.utils.save_image(gt_image, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))
        for key in keys:
            if key not in render_pkg:
                print(f"Skip missing key '{key}'. Available keys: {sorted(render_pkg.keys())}")
                continue
            out = render_pkg[key]
            out = prepare_output_image(out, key, render_pkg)
            torchvision.utils.save_image(out, os.path.join(path_prefix, key, '{0:05d}'.format(idx) + ".png"))
            
    psnr_avg /= len(views)
    ssim_avg /= len(views)
    lpips_avg = None if args.no_lpips else lpips_avg / len(views)
    results_dict = {}
    results_dict["psnr_avg"] = psnr_avg
    results_dict["ssim_avg"] = ssim_avg
    results_dict["lpips_avg"] = lpips_avg
    print("\n[ITER {}] Evaluating {} set: PSNR {} SSIM {} LPIPS {}".format(iteration, name, psnr_avg, ssim_avg, lpips_avg))
    with open(os.path.join(model_path, name, "nvs_results.json"), "w") as f:
        json.dump(results_dict, f, indent=4)
    print("Results saved to", os.path.join(model_path, name, "nvs_results.json"))
    
def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, opt):
    with torch.no_grad():
        gaussians = GlossySurfelsModel(dataset.sh_degree)
        gaussians.init_envmap(dataset)

        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        gaussians.get_envmap_1.build_mips()
        gaussians.build_bvh()      
        # gaussians.env_map.update_pdf()
        # transform = torch.tensor([
        #     [0, -1, 0], 
        #     [0, 0, 1], 
        #     [-1, 0, 0]
        # ], dtype=torch.float32, device="cuda")
        # gaussians.env_map.set_transform(transform)
        
        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
             render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, opt)

        if not skip_test:
             render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background, opt)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="re")
    model = ModelParams(parser)
    op = OptimizationParams(parser)
    pipeline = PipelineParams(parser)
    parser.add_argument('-bg', "--background_color", type=float, default=1,
                        help="If set, use it as background color")
    parser.add_argument("--albedo_rescale", default=0, type=int, help="0: no scale; 1: single channel scale; 2: three channel scale")
    parser.add_argument("--iteration", default=50000, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--no_save", default=False, action='store_true')
    parser.add_argument("--no_lpips", default=False, action='store_true')
    parser.add_argument("-c", "--start_checkpoint", type=str, default=None)
    parser.add_argument("-e", "--extra", default='', type=str)
    parser.add_argument(
        "--render_keys",
        nargs="+",
        default=["render", "base_color_map", "roughness_map", "metallic_map"],
        help="Keys from render_pkg to save.",
    )
    args = parse_args_with_cfg(parser)
    dataset = model.extract(args)
    pipe = pipeline.extract(args)
    opt = op.extract(args)
    if args.iteration > opt.indirect_from_iter:
        opt.indirect = 1
    if args.iteration > opt.gs_light_iter:
        opt.gs_light = 1

    # Initialize system state (RNG)
    # safe_state(args.quiet)

    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, opt)
