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
import random
import hashlib
import json
import numpy as np
import torch
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from scene.glossysurfels_model import GlossySurfelsModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from PIL import Image
from pathlib import Path
import torch.nn.functional as F
from torchvision.utils import save_image
from utils.general_utils import PILtoTorch
import time
def prepare_normal_depth_prior(cams):
    print("Preparing normal and depth prior...")
    start_time = time.time()
    depth_pipe = None
    normal_pipe = None
    cache_root = Path(os.environ.get(
        "GLOSSYSURFELS_PRIOR_CACHE", Path.home() / ".cache" / "glossysurfels" / "priors"
    ))
    cache_root.mkdir(parents=True, exist_ok=True)

    def get_cam_cache_path(cam):
        image = Path(cam.image_path).resolve()
        identity = f"{image}|{image.stat().st_mtime_ns}|{cam.image_width}x{cam.image_height}"
        return cache_root / f"{hashlib.sha256(identity.encode('utf-8')).hexdigest()}.pt"

    # Load Priors
    for cam in cams:
        cache_path = get_cam_cache_path(cam)

        # Try to load from cache
        if cache_path is not None and os.path.exists(cache_path):
            cache = torch.load(cache_path, map_location="cuda")
            cam.depth_prior = cache["depth_prior"]
            cam.normal_prior = cache["normal_prior"]
            cam.depth_prior.requires_grad = False
            cam.normal_prior.requires_grad = False
            continue

        # Load pipelines
        if depth_pipe is None:
            from diffusers import DiffusionPipeline

            print("Loading depth pipe...")
            depth_pipe = DiffusionPipeline.from_pretrained(
                "GonzaloMG/marigold-e2e-ft-depth",
                custom_pipeline="GonzaloMG/marigold-e2e-ft-depth",
            ).to("cuda")
        if normal_pipe is None:
            print("Loading normal pipe...")
            normal_pipe = DiffusionPipeline.from_pretrained(
                "GonzaloMG/marigold-e2e-ft-normals",
                custom_pipeline="GonzaloMG/marigold-e2e-ft-normals",
            ).to("cuda")

        gt_image = cam.original_image.cuda()

        # Depth
        with torch.no_grad():
            depth_out = depth_pipe(gt_image)
            depth_prior = torch.from_numpy(depth_out.prediction).float().cuda() # MaxMin[0,1] Shape: [1,H,W,1]
            depth_prior = depth_prior.squeeze(-1)
            cam.depth_prior = depth_prior
        del depth_out
        cam.depth_prior.requires_grad = False
        
        # Normal
        with torch.no_grad():
            normal_out = normal_pipe(gt_image)
            normal_prior = torch.from_numpy(normal_out.prediction).float().cuda()  # [1,H,W,3]
            normal_prior = normal_prior.squeeze(0)  # [H,W,3]
        del normal_out
        normal_prior *= -1  # 坐标系转换 Colmap
        R = cam.R
        normal_prior_world = torch.matmul(normal_prior, R.T)
        normal_prior_world = F.normalize(normal_prior_world, dim=-1)
        normal_prior_world = normal_prior_world.permute(2, 0, 1)  # [3,H,W]
        cam.normal_prior = normal_prior_world
        cam.normal_prior.requires_grad = False

        # Save cache
        if cache_path is not None:
            torch.save(
                {
                    "depth_prior": cam.depth_prior.detach().cpu(),
                    "normal_prior": cam.normal_prior.detach().cpu(),
                },
                cache_path
            )
        
        # Test
        # output_dir = "./outputs/test_normal"
        # os.makedirs(output_dir, exist_ok=True)
        # normal_world_vis = (normal_prior_world + 1.0) / 2.0
        # cam_id = Path(cam.image_path).stem
        # save_image(normal_world_vis, os.path.join(output_dir, f"cam_{cam_id}_normal_world.png"))

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Time taken: {elapsed_time:.2f} seconds")

# Compatibility import for scripts outside this checkout.
RefGaussianModel = GlossySurfelsModel


class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=True, resolution_scales=[1.0]):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.batch_size = args.batch_size
        self.loaded_iter = None
        self.gaussians = gaussians

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}
        
        self.light_rotate = False

        if os.path.exists(os.path.join(args.source_path, "sparse")):
            scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.eval)
        elif os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
            if "blender_LDR" in args.source_path:
                print("Found keyword blender_LDR, assuming Stanford ORB data set!")
                scene_info = sceneLoadTypeCallbacks["StanfordORB"](args.source_path, args.white_background, args.eval)
            elif "synthetic4relight" in args.source_path:
                print("Found Synthetic4Relight, assuming Synthetic4Relight data set!")
                scene_info = sceneLoadTypeCallbacks["Synthetic4Relight"](args.source_path, args.white_background, args.eval)
                self.light_rotate = True
            elif "TensoIR" in args.source_path:
                print("Found transforms_train.json file, assuming TensoIR data set!")
                scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, args.white_background, args.eval)
                self.light_rotate = True
            else:
                print("Found transforms_train.json file, assuming Blender data set!")
                scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, args.white_background, args.eval)
        else:
            assert False, "Could not recognize scene type!"

        if not self.loaded_iter:
            with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
                dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
            # random.shuffle(scene_info.test_cameras)  # Multi-res consistent random shuffling

        self.cameras_extent = scene_info.nerf_normalization["radius"]

        for resolution_scale in resolution_scales:
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args)
            print("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args)

        self.train_rays = {}
        for resolution_scale in resolution_scales:
            train_rays_o = []
            train_rays_d = []
            train_rays_rgb = []
            for cam in self.train_cameras[resolution_scale]:
                rays_o, rays_d = cam.get_rays()
                rays_rgb = cam.get_rays_rgb()
                train_rays_o.append(rays_o) 
                train_rays_d.append(rays_d) 
                train_rays_rgb.append(rays_rgb) 
            train_rays_o = torch.cat(train_rays_o, dim=0)
            train_rays_d = torch.cat(train_rays_d, dim=0)
            train_rays_rgb = torch.cat(train_rays_rgb, dim=0)
            self.train_rays[resolution_scale] = (train_rays_o, train_rays_d, train_rays_rgb)
            
        
        if not self.loaded_iter and getattr(args, "load_prior", False):
            prepare_normal_depth_prior(self.getTrainCameras())
        
        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                        "point_cloud",
                                                        "iteration_" + str(self.loaded_iter),
                                                        "point_cloud.ply"))        
        else:
            self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent, args)

    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]
    
    def get_batch_rays(self, scale=1.0):
        train_rays_o, train_rays_d, train_rays_rgb = self.train_rays[scale]
        ray_id = torch.randint(0, train_rays_o.shape[0], (self.batch_size,), device="cuda")
        return train_rays_o[ray_id], train_rays_d[ray_id], train_rays_rgb[ray_id]