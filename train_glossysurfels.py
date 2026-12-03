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

import os
import torch
import json
from collections import defaultdict
from random import randint
from utils.loss_utils import calculate_loss, l1_loss
from gaussian_renderer import render_mesh_reflections, render_sh_initialization, render_primitive_pbr, render_glossysurfels
import sys
from scene import Scene, GlossySurfelsModel
from utils.general_utils import safe_state
import numpy as np
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments.glossysurfels import ModelParams, PipelineParams, OptimizationParams
from datetime import datetime
from torchvision.utils import save_image, make_grid
import torch.nn.functional as F
from utils.image_utils import visualize_depth
from utils.mesh_utils import GaussianExtractor, post_process_mesh
from lpipsPyTorch import lpips
from utils.loss_utils import ssim
import time
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


class ComponentTimer:
    def __init__(self, enabled=False):
        self.requested = enabled
        self.enabled = enabled
        self.times = defaultdict(float)
        self.counts = defaultdict(int)

    def set_active(self, active):
        self.enabled = self.requested and active

    def add(self, name, seconds):
        if not self.enabled:
            return
        self.times[name] += seconds
        self.counts[name] += 1

    def time_cuda(self, name):
        return _TimedBlock(self, name)

    def summary(self):
        total = sum(self.times.values())
        components = {}
        for name in sorted(self.times.keys()):
            seconds = self.times[name]
            count = self.counts[name]
            components[name] = {
                "seconds": seconds,
                "minutes": seconds / 60.0,
                "count": count,
                "avg_ms": seconds * 1000.0 / max(count, 1),
                "percent_of_profiled_time": seconds * 100.0 / total if total > 0 else 0.0,
            }
        return {"total_profiled_seconds": total, "components": components}

    def save(self, model_path, suffix=""):
        if not self.requested:
            return
        os.makedirs(model_path, exist_ok=True)
        summary = self.summary()
        json_path = os.path.join(model_path, "component_time_profile{}.json".format(suffix))
        txt_path = os.path.join(model_path, "component_time_profile{}.txt".format(suffix))
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)
        with open(txt_path, "w") as f:
            f.write("Component-wise training time profile\n")
            f.write("Total profiled time: {:.3f}s\n".format(summary["total_profiled_seconds"]))
            for name, row in summary["components"].items():
                f.write(
                    "{}: {:.3f}s, {:.3f}min, count={}, avg={:.3f}ms, {:.2f}%\n".format(
                        name,
                        row["seconds"],
                        row["minutes"],
                        row["count"],
                        row["avg_ms"],
                        row["percent_of_profiled_time"],
                    )
                )
        print("\n[Component profile] Saved to {}".format(json_path))


class _TimedBlock:
    def __init__(self, timer, name):
        self.timer = timer
        self.name = name
        self.start = None

    def __enter__(self):
        if self.timer.enabled:
            torch.cuda.synchronize()
            self.start = time.perf_counter()

    def __exit__(self, exc_type, exc, tb):
        if self.timer.enabled:
            torch.cuda.synchronize()
            self.timer.add(self.name, time.perf_counter() - self.start)


def train_glossysurfels(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint):
    first_iter = 0
    tb_writer = prepare_output_and_logger()

    # Set up parameters 
    TOT_ITER = opt.iterations + 1
    TEST_INTERVAL = 1000
    MESH_EXTRACT_INTERVAL = 2000

    # For real scenes
    USE_ENV_SCOPE = opt.use_env_scope  # False
    if USE_ENV_SCOPE:
        center = [float(c) for c in opt.env_scope_center]
        ENV_CENTER = torch.tensor(center, device='cuda')
        ENV_RADIUS = opt.env_scope_radius
        METALLIC_MSK_LOSS_W = 0.4

    gaussians = GlossySurfelsModel(dataset.sh_degree)
    set_gaussian_para(gaussians, opt, vol=(opt.volume_render_until_iter > opt.init_until_iter)) # #
    scene = Scene(dataset, gaussians)  # init all parameters(pos, scale, rot...) from pcds
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
        if first_iter > opt.indirect_from_iter:
            opt.indirect = 1
        if first_iter > opt.gs_light_iter:
            opt.gs_light = 1
        if first_iter >= opt.gs_trace_iter:
            gaussians.build_bvh()

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    gaussExtractor = GaussianExtractor(gaussians, render_sh_initialization, pipe, bg_color=bg_color) 

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)
    component_timer = ComponentTimer(getattr(opt, "profile_train_components", False))
    profile_start_iter = max(0, getattr(opt, "profile_train_start_iter", 0))
    profile_stop_iter = getattr(opt, "profile_train_stop_iter", -1)
    profile_dump_iter = getattr(opt, "profile_train_dump_iter", -1)
    profile_dumped = False

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_dist_for_log = 0.0
    ema_normal_for_log = 0.0
    ema_normal_smooth_for_log = 0.0
    ema_depth_smooth_for_log = 0.0
    ema_psnr_for_log = 0.0
    psnr_test = 0

    progress_bar = tqdm(range(first_iter, TOT_ITER), desc="Training progress")
    first_iter += 1
    iteration = first_iter
    max_point=False
    timesum = 0

    print(f'Propagation until: {opt.normal_prop_until_iter }')
    print(f'Densify until: {opt.densify_until_iter}')
    print(f'Total iterations: {TOT_ITER}')

    initial_stage = opt.initial
    if not initial_stage:
        opt.init_until_iter = 0
    
    if dataset.load_prior:
        opt.normal_prior=1

    # Training loop
    while iteration < TOT_ITER:
        component_timer.set_active(iteration >= profile_start_iter and (profile_stop_iter < 0 or iteration <= profile_stop_iter))
        iter_start.record()

        with component_timer.time_cuda("learning_rate_update"):
            gaussians.update_learning_rate(iteration)

        # Increase SH levels every 1000 iterations
        if iteration > opt.feature_rest_from_iter and iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Control the init stage
        if iteration > opt.init_until_iter:
            initial_stage = False
        
        # Control the indirect stage
        if iteration == opt.indirect_from_iter + 1:
            opt.indirect = 1
            
        if iteration == opt.gs_light_iter + 1:
            opt.gs_light = 1

        if iteration == (opt.volume_render_until_iter + 1) and opt.volume_render_until_iter > opt.init_until_iter:
            reset_gaussian_para(gaussians, opt)

        # Initialize envmap
        if not initial_stage:
            if iteration <= opt.volume_render_until_iter:
                envmap2 = gaussians.get_envmap_2 
                with component_timer.time_cuda("envmap_mip_build"):
                    envmap2.build_mips()
            else:
                envmap = gaussians.get_envmap_1
                with component_timer.time_cuda("envmap_mip_build"):
                    envmap.build_mips()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        # Set render
        render = select_glossysurfels_renderer(iteration, opt, initial_stage)
        # start_time = time.perf_counter()
        with component_timer.time_cuda("render_forward"):
            render_pkg = render(viewpoint_cam, gaussians, pipe, background, srgb=opt.srgb, opt=opt)
        if component_timer.enabled:
            component_timer.add("mirror_reflection_trace", float(render_pkg.get("tracing_time_ms", 0.0)) / 1000.0)
        # total_time = time.perf_counter() - start_time
        # timesum += total_time
        # if iteration % 1000 == 0:
        #     fps = 1000 / timesum
        #     print(f"FPS: {fps:.2f}")
        #     timesum = 0
        # fps = 1 / total_time
        # print(f"FPS: {fps:.2f}")
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        gt_image = viewpoint_cam.original_image.cuda()

        with component_timer.time_cuda("loss_and_regularization"):
            total_loss, tb_dict = calculate_loss(viewpoint_cam, gaussians, render_pkg, opt, iteration)
        dist_loss, normal_loss, loss, Ll1, normal_smooth_loss, depth_smooth_loss = tb_dict["loss_dist"], tb_dict["loss_normal_render_depth"], tb_dict["loss0"], tb_dict["loss_l1"], tb_dict["loss_normal_smooth"], tb_dict["loss_depth_smooth"] 
        
        # if iteration > opt.gs_trace_iter and iteration > opt.indirect_from_iter:
        #     indirect = render_pkg["indirect_map"].permute(1,2,0)
        #     out = render_pkg["render"].permute(1,2,0)
        #     mask = render_pkg["visibility"].squeeze(0).bool()
        #     total_loss += 0.01 * (indirect[mask] - out[mask]).abs().mean()
        
        def get_outside_msk():
            return None if not USE_ENV_SCOPE else torch.sum((gaussians.get_xyz - ENV_CENTER[None])**2, dim=-1) > ENV_RADIUS**2
        
        if USE_ENV_SCOPE and 'metallic_map' in render_pkg:
            with component_timer.time_cuda("env_scope_regularization"):
                metallics = gaussians.get_metallic
                metallic_msk_loss = metallics[get_outside_msk()].mean()
                total_loss += METALLIC_MSK_LOSS_W * metallic_msk_loss
        
        with component_timer.time_cuda("backward"):
            total_loss.backward()

        iter_end.record()
        with torch.no_grad():
            # if iteration > opt.indirect_from_iter:
            #     TEST_INTERVAL = 1
            
            if iteration % TEST_INTERVAL == 0 or iteration == first_iter + 1 or iteration == opt.volume_render_until_iter + 1:
                with component_timer.time_cuda("training_visualization"):
                    save_training_vis(viewpoint_cam, gaussians, background, render, pipe, opt, iteration, initial_stage)

            ema_loss_for_log = 0.4 * loss + 0.6 * ema_loss_for_log
            ema_dist_for_log = 0.4 * dist_loss + 0.6 * ema_dist_for_log
            ema_normal_for_log = 0.4 * normal_loss + 0.6 * ema_normal_for_log
            ema_normal_smooth_for_log = 0.4 * normal_smooth_loss + 0.6 * ema_normal_smooth_for_log
            ema_depth_smooth_for_log = 0.4 * depth_smooth_loss + 0.6 * ema_depth_smooth_for_log
            ema_psnr_for_log = 0.4 * psnr(image, gt_image).mean().double().item() + 0.6 * ema_psnr_for_log
            if iteration % 10 == 0:
                loss_dict = {
                    "Loss": f"{ema_loss_for_log:.{5}f}",
                    "Distort": f"{ema_dist_for_log:.{5}f}",
                    "Normal": f"{ema_normal_for_log:.{5}f}",
                    "Points": f"{len(gaussians.get_xyz)}",
                    "PSNR-train": f"{ema_psnr_for_log:.{4}f}",
                    "PSNR-test": f"{psnr_test:.{4}f}"
                }
                progress_bar.set_postfix(loss_dict)
                progress_bar.update(10)
            if iteration == TOT_ITER:
                progress_bar.close()

            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                with component_timer.time_cuda("save_point_cloud"):
                    scene.save(iteration)

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                with component_timer.time_cuda("save_checkpoint"):
                    torch.save((gaussians.capture(), iteration), scene.model_path + f"/chkpnt{iteration}.pth")

            if iteration in testing_iterations:
                with component_timer.time_cuda("evaluation"):
                    psnr_test = evaluate_psnr(scene, render, {"pipe": pipe, "bg_color": background, "opt": opt}, iteration)
            
            if iteration > opt.densify_until_iter and iteration < opt.relocate_until_iter:
                densification_interval = 100
                if iteration % densification_interval == 0:
                    with component_timer.time_cuda("material_guided_relocation"):
                        dead_mask = (gaussians.get_opacity <= 0.05).squeeze(-1)
                        gaussians.relocate_by_material(dead_mask)
             
            # Densification
            if iteration < opt.densify_until_iter and iteration != opt.volume_render_until_iter:
                with component_timer.time_cuda("densification_stats"):
                    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter],
                                                                         radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration <= opt.init_until_iter:
                    opacity_reset_intval = 3000
                    densification_interval = 100
                elif iteration <= opt.normal_prop_until_iter :
                    opacity_reset_intval = 3000
                    densification_interval = opt.densification_interval_when_prop
                else:
                    opacity_reset_intval = 3000
                    densification_interval = 100

                if iteration > opt.densify_from_iter and iteration % densification_interval == 0:
                    if iteration > opt.volume_render_until_iter and opt.volume_render_until_iter > opt.init_until_iter:
                        if iteration % (2 * densification_interval) == 0:
                            dead_mask = (gaussians.get_opacity <= 0.05).squeeze(-1)  
                            with component_timer.time_cuda("material_guided_relocation"):
                                gaussians.relocate_by_material(dead_mask)
                            # gaussians.add_new_gs(opt.cap_max)
                        else:
                            size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                            with component_timer.time_cuda("densify_and_prune"):
                                gaussians.densify_and_prune(opt.densify_grad_threshold, opt.prune_opacity_threshold, scene.cameras_extent,
                                                    size_threshold)
                    else:
                        size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                        with component_timer.time_cuda("densify_and_prune"):
                            gaussians.densify_and_prune(opt.densify_grad_threshold, opt.prune_opacity_threshold, scene.cameras_extent,
                                                        size_threshold)

                HAS_RESET0 = False
                if iteration % opacity_reset_intval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    HAS_RESET0 = True
                    with component_timer.time_cuda("opacity_material_reset"):
                        outside_msk = get_outside_msk()
                        gaussians.reset_opacity_mask0()
                        gaussians.reset_metallic_mask(exclusive_msk=outside_msk)
                if opt.opac_lr0_interval > 0 and (
                        opt.init_until_iter < iteration <= opt.normal_prop_until_iter ) and iteration % opt.opac_lr0_interval == 0:
                    with component_timer.time_cuda("opacity_lr_update"):
                        gaussians.set_opacity_lr(opt.opacity_lr)
                if (opt.init_until_iter < iteration <= opt.normal_prop_until_iter ) and iteration % opt.normal_prop_interval == 0:
                    if not HAS_RESET0:
                        with component_timer.time_cuda("normal_prior_propagation_reset"):
                            outside_msk = get_outside_msk()
                            gaussians.reset_opacity_mask1(exclusive_msk=outside_msk)
                            if iteration > opt.volume_render_until_iter and opt.volume_render_until_iter > opt.init_until_iter:
                                gaussians.dist_xyz(exclusive_msk=outside_msk)

                            gaussians.reset_scale(exclusive_msk=outside_msk)
                            if opt.opac_lr0_interval > 0 and iteration != opt.normal_prop_until_iter :
                                gaussians.set_opacity_lr(0.0)
            
            if iteration >= opt.gs_trace_iter:
                with component_timer.time_cuda("bvh_update"):
                    gaussians.build_bvh()
                
            # if (iteration >= opt.indirect_from_iter and iteration % MESH_EXTRACT_INTERVAL == 0) or iteration == (opt.indirect_from_iter):
            #     if not HAS_RESET0:
            #         gaussExtractor.reconstruction(scene.getTrainCameras())
            #         if 'ref_real' in dataset.source_path:
            #             mesh = gaussExtractor.extract_mesh_unbounded(resolution=opt.mesh_res)
            #         else:
            #             depth_trunc = (gaussExtractor.radius * 2.0) if opt.depth_trunc < 0  else opt.depth_trunc
            #             voxel_size = (depth_trunc / opt.mesh_res) if opt.voxel_size < 0 else opt.voxel_size
            #             sdf_trunc = 5.0 * voxel_size if opt.sdf_trunc < 0 else opt.sdf_trunc
            #             mesh = gaussExtractor.extract_mesh_bounded(voxel_size=voxel_size, sdf_trunc=sdf_trunc, depth_trunc=depth_trunc)
            #         mesh = post_process_mesh(mesh, cluster_to_keep=opt.num_cluster)
            #         # ply_path = os.path.join(model_path,f'test_{iteration:06d}.ply')
            #         # o3d.io.write_triangle_mesh(ply_path, mesh)
            #         gaussians.update_mesh(mesh)

            if iteration < TOT_ITER:
                with component_timer.time_cuda("optimizer_step"):
                    gaussians.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none=True)

        iteration += 1

        if (
            component_timer.requested
            and profile_dump_iter > 0
            and not profile_dumped
            and iteration > profile_dump_iter
        ):
            component_timer.save(scene.model_path, suffix="_iter{}".format(profile_dump_iter))
            print("[Component profile] Dumped profile at iteration {}.".format(profile_dump_iter))
            profile_dumped = True

        if component_timer.requested and profile_stop_iter > 0 and iteration > profile_stop_iter:
            component_timer.save(scene.model_path)
            print("[Component profile] Stopped early at iteration {} by --profile_train_stop_iter.".format(profile_stop_iter))
            return

    component_timer.save(scene.model_path)

def select_glossysurfels_renderer(iteration, opt, initial_stage):
    if initial_stage:
        render = render_sh_initialization
    elif iteration <= opt.volume_render_until_iter:
        render = render_primitive_pbr
    elif iteration <= opt.gs_trace_iter:   
        render = render_mesh_reflections
    else:
        render = render_glossysurfels
    return render

def set_gaussian_para(gaussians, opt, vol=False):
    gaussians.enlarge_scale = opt.enlarge_scale
    gaussians.rough_msk_thr = opt.rough_msk_thr 
    gaussians.init_roughness_value = opt.init_roughness_value
    gaussians.init_metallic_value = opt.init_metallic_value
    gaussians.metallic_msk_thr = opt.metallic_msk_thr

def reset_gaussian_para(gaussians, opt):
    gaussians.reset_base_color()
    gaussians.reset_metallic(opt.init_metallic_value)
    gaussians.reset_roughness(opt.init_roughness_value)
    gaussians.metallic_msk_thr = opt.metallic_msk_thr
    gaussians.rough_msk_thr = opt.rough_msk_thr

def save_training_vis(viewpoint_cam, gaussians, background, render_fn, pipe, opt, iteration, initial_stage):
    with torch.no_grad():
        render_pkg = render_fn(viewpoint_cam, gaussians, pipe, background, srgb=opt.srgb, opt=opt)

        error_map = torch.abs(viewpoint_cam.original_image.cuda() - render_pkg["render"])

        if initial_stage:
            visualization_list = [
                viewpoint_cam.original_image.cuda(),
                render_pkg["render"], 
                render_pkg["rend_alpha"].repeat(3, 1, 1),
                visualize_depth(render_pkg["surf_depth"]),  
                render_pkg["rend_normal"] * 0.5 + 0.5, 
                render_pkg["surf_normal"] * 0.5 + 0.5, 
                error_map 
            ]

        elif iteration <= opt.volume_render_until_iter:
            visualization_list = [
                viewpoint_cam.original_image.cuda(),  
                render_pkg["render"], 
                render_pkg["base_color_map"], 
                render_pkg["diffuse_map"],      
                render_pkg["specular_map"],  
                render_pkg["metallic_map"].repeat(3, 1, 1),  
                render_pkg["roughness_map"].repeat(3, 1, 1),
                render_pkg["rend_alpha"].repeat(3, 1, 1),  
                visualize_depth(render_pkg["surf_depth"]), 
                render_pkg["rend_normal"] * 0.5 + 0.5,  
                render_pkg["surf_normal"] * 0.5 + 0.5, 
                error_map
            ]
            if opt.indirect:
                visualization_list += [
                    render_pkg["visibility"].repeat(3, 1, 1),
                    render_pkg["direct_light"],
                    render_pkg["indirect_light"],
                ]

        elif iteration <= opt.indirect_from_iter:
            visualization_list = [
                viewpoint_cam.original_image.cuda(),  
                render_pkg["render"],  
                render_pkg["base_color_map"],  
                render_pkg["diffuse_map"],
                render_pkg["specular_map"],
                render_pkg["metallic_map"].repeat(3, 1, 1),  
                render_pkg["roughness_map"].repeat(3, 1, 1),
                render_pkg["rend_alpha"].repeat(3, 1, 1),  
                visualize_depth(render_pkg["surf_depth"]),  
                render_pkg["rend_normal"] * 0.5 + 0.5,  
                render_pkg["surf_normal"] * 0.5 + 0.5,  
                error_map, 
            ]
        else:
            visualization_list = [
                viewpoint_cam.original_image.cuda(),  
                render_pkg["render"],  
                render_pkg["base_color_map"],  
                render_pkg["diffuse_map"],
                render_pkg["specular_map"],
                render_pkg["metallic_map"].repeat(3, 1, 1),  
                render_pkg["roughness_map"].repeat(3, 1, 1),
                render_pkg["rend_alpha"].repeat(3, 1, 1),  
                visualize_depth(render_pkg["surf_depth"]),  
                render_pkg["rend_normal"] * 0.5 + 0.5,  
                render_pkg["surf_normal"] * 0.5 + 0.5, 
                render_pkg["indirect_color"],
                render_pkg["visibility"].repeat(3, 1, 1),
                render_pkg["hit_normal"] * 0.5 + 0.5, 
                render_pkg["dl2"],  
                error_map, 
            ]
            
  

        grid = torch.stack(visualization_list, dim=0)
        grid = make_grid(grid, nrow=4)
        # scale = grid.shape[-2] / 800
        # scale = 1.0
        # grid = F.interpolate(grid[None], (int(grid.shape[-2] / scale), int(grid.shape[-1] / scale)))[0]
        save_image(grid, os.path.join(args.visualize_path, f"{iteration:06d}.png"))

        if not initial_stage:
            if opt.volume_render_until_iter > opt.init_until_iter and iteration <= opt.volume_render_until_iter:
                env_dict = gaussians.render_env_map_2() 
            else:
                env_dict = gaussians.render_env_map_1()

            grid = [
                env_dict["env1"].permute(2, 0, 1),
                env_dict["env2"].permute(2, 0, 1),
            ]
            grid = make_grid(grid, nrow=1, padding=10)
            save_image(grid, os.path.join(args.visualize_path, f"{iteration:06d}_env.png"))
      
def prepare_output_and_logger():    
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
    args.visualize_path = os.path.join(args.model_path, "visualize")
    
    os.makedirs(args.visualize_path, exist_ok=True)
    print("Visualization folder: {}".format(args.visualize_path))
    
    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def get_mae(gt_normal, normal):
    mae = (gt_normal*normal).sum(0).clamp(-1, 1).arccos().mean() * 180 / np.pi
    return mae

@torch.no_grad()
def evaluate_psnr(scene, renderFunc, renderkwargs, iteration):
    eval_path = os.path.join(scene.model_path, "eval", "ours_{}".format(iteration))
    os.makedirs(eval_path, exist_ok=True)
    psnr_test = 0.0
    ssim_test = 0.0
    lpips_test = 0.0
    normal_mae = 0.0
    torch.cuda.empty_cache()
    if len(scene.getTestCameras()):
        for idx, viewpoint in enumerate(tqdm(scene.getTestCameras())):
            render_pkg = renderFunc(viewpoint, scene.gaussians, **renderkwargs)
            image = torch.clamp(render_pkg["render"], 0.0, 1.0)
            gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
            gt_normal = viewpoint.get_normal()
            if gt_normal is not None:
                normal = (render_pkg["rend_normal"].cuda())
                normal_bg = torch.tensor([0.0, 0.0, 1.0], device='cuda')
                mask = viewpoint.get_mask(renderkwargs["bg_color"]).cuda()
                normal = normal * mask + normal_bg[:, None, None] * ~mask
                normal = F.normalize(normal, dim=0)
                normal_mae += get_mae(gt_normal, normal).mean().double().item()
            psnr_test += psnr(image, gt_image).mean().double()
            ssim_test += ssim(image, gt_image).double()
            lpips_test += lpips(image, gt_image, net_type='vgg').double()
            
            save_image(image, os.path.join(eval_path, '{0:05d}'.format(idx) + ".png"))
        psnr_test /= len(scene.getTestCameras())
        ssim_test /= len(scene.getTestCameras())
        lpips_test /= len(scene.getTestCameras())
        normal_mae /= len(scene.getTestCameras())
        print("\n[ITER {}] Evaluating test set: PSNR {} SSIM {} LPIPS {} normal_mae {}".format(iteration, psnr_test, ssim_test, lpips_test.item(), normal_mae))
        with open(os.path.join(eval_path, "psnr.txt"), 'w') as psnr_f:
            psnr_f.write(f"PSNR={psnr_test:.6f}\n")
            psnr_f.write(f"SSIM={ssim_test:.6f}\n")
            psnr_f.write(f"LPIPS={lpips_test.item():.6f}\n")
            psnr_f.write(f"MAE={normal_mae:.6f}\n")
    torch.cuda.empty_cache()
    return psnr_test

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[10000,20000,30000,40000,45000,50000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[20000])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(sys.argv[1:])
    args.checkpoint_iterations.append(args.iterations)
    args.save_iterations.append(args.iterations)
    args.test_iterations = args.test_iterations + [i for i in range(10000, args.iterations+1, 5000)]
    args.test_iterations.append(args.volume_render_until_iter)

    if not args.model_path:
        current_time = datetime.now().strftime('%m%d_%H%M')
        last_subdir = os.path.basename(os.path.normpath(args.source_path))
        args.model_path = os.path.join(
            "./output/", f"{last_subdir}/",
            f"{last_subdir}-{current_time}"
        )
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    train_glossysurfels(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint)

    # All done
    print("\nTraining complete.")
