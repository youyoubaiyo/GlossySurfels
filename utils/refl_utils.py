import torch
import numpy as np
import nvdiffrast.torch as dr
from .general_utils import safe_normalize, flip_align_view
from utils.sh_utils import eval_sh
import kornia
from pathlib import Path

env_rayd1 = None
FG_LUT = torch.from_numpy(np.fromfile(Path(__file__).resolve().parents[1] / "assets" / "bsdf_256_256.bin", dtype=np.float32).reshape(1, 256, 256, 2)).cuda()


pixel_camera = None
def sample_camera_rays(HWK, R, T):
    H,W,K = HWK
    R = R.T # NOTE!!! the R rot matrix is transposed save in 3DGS
    
    global pixel_camera
    if pixel_camera is None or pixel_camera.shape[0] != H:
        K = K.astype(np.float32)
        i, j = np.meshgrid(np.arange(W, dtype=np.float32),
                        np.arange(H, dtype=np.float32),
                        indexing='xy')
        xy1 = np.stack([i, j, np.ones_like(i)], axis=2)
        pixel_camera = np.dot(xy1, np.linalg.inv(K).T)
        pixel_camera = torch.tensor(pixel_camera).cuda()

    rays_o = (-R.T @ T.unsqueeze(-1)).flatten()
    pixel_world = (pixel_camera - T[None, None]).reshape(-1, 3) @ R
    rays_d = pixel_world - rays_o[None]
    rays_d = rays_d / torch.norm(rays_d, dim=1, keepdim=True)
    rays_d = rays_d.reshape(H,W,3)
    return rays_d, rays_o

def sample_camera_rays_unnormalize(HWK, R, T):
    H,W,K = HWK
    R = R.T # NOTE!!! the R rot matrix is transposed save in 3DGS
    
    global pixel_camera
    if pixel_camera is None or pixel_camera.shape[0] != H:
        K = K.astype(np.float32)
        i, j = np.meshgrid(np.arange(W, dtype=np.float32),
                        np.arange(H, dtype=np.float32),
                        indexing='xy')
        xy1 = np.stack([i, j, np.ones_like(i)], axis=2)
        pixel_camera = np.dot(xy1, np.linalg.inv(K).T)
        pixel_camera = torch.tensor(pixel_camera).cuda()

    rays_o = (-R.T @ T.unsqueeze(-1)).flatten()
    pixel_world = (pixel_camera - T[None, None]).reshape(-1, 3) @ R
    rays_d = pixel_world - rays_o[None]
    rays_d = rays_d.reshape(H,W,3)
    return rays_d, rays_o

def reflection(w_o, normal):
    NdotV = torch.sum(w_o*normal, dim=-1, keepdim=True)
    w_k = 2*normal*NdotV - w_o
    return w_k, NdotV

def shade_glossysurfels_relighting(envmap: torch.Tensor, viewpoint_cam, albedo, HWK, R, T, normal_map, render_alpha, pipe=None, scaling_modifier=1.0,
                              metallic=None, roughness=None, pc=None, surf_depth=None, indirect_light_in=None):  # RT W2C
    global FG_LUT
    H, W, K = HWK
    rays_cam, rays_o = sample_camera_rays(HWK, R, T)
    w_o = -rays_cam
    rays_refl, NdotV = reflection(w_o, normal_map)
    rays_refl = safe_normalize(rays_refl)

    # Query BSDF
    fg_uv = torch.cat([NdotV, roughness], -1).clamp(0, 1)
    fg = dr.texture(FG_LUT, fg_uv.reshape(1, -1, 1, 2).contiguous(), filter_mode="linear",
                    boundary_mode="clamp").reshape(1, H, W, 2)
    # Compute direct light
    direct_light = envmap.relight(rays_refl, roughness=roughness)
    diffuse = envmap(rays_refl, mode="diffuse")
    specular_weight = ((0.04 * (1 - metallic) + albedo * metallic) * fg[0][..., 0:1] + fg[0][..., 1:2])

    # visibility
    visibility = torch.ones_like(render_alpha)
    if indirect_light_in is not None: 
        indirect = True 
        spec = True
    else: 
        indirect = True 
        spec = False
    indirect_light = torch.zeros_like(albedo)
    hit_normal = torch.zeros_like(albedo)
    dl2 = torch.zeros_like(albedo)
    hit_depth = torch.zeros_like(metallic)
    if pc.gaussian_tracer is not None and indirect:
        mask_final = (render_alpha > 0)[..., 0]

        rays_cam, rays_o = sample_camera_rays_unnormalize(HWK, R, T)
        w_o = safe_normalize(-rays_cam)
        # import pdb;pdb.set_trace()
        rays_refl, _ = reflection(w_o, normal_map)
        rays_refl = safe_normalize(rays_refl)
        intersections = rays_o + surf_depth.permute(1, 2, 0) * rays_cam
        orig = intersections + rays_refl * pipe.light_t_min
        # import pdb;pdb.set_trace()
        positions = orig[mask_final].float().cuda()
        rays_refl = rays_refl[mask_final].float().cuda()

        trace_outputs = pc.trace(positions, rays_refl,
                                 camera_center=viewpoint_cam.camera_center, spec=spec)

        visibility[mask_final] = 1 - trace_outputs['alpha'].unsqueeze(-1)
        # visibility = torch.where(visibility < 0.1, torch.zeros_like(visibility), torch.ones_like(visibility))
        indirect_light[mask_final] = trace_outputs['color'].squeeze(1)
        hit_normal[mask_final] = trace_outputs['normal'].squeeze(1)
        dl2[mask_final] = trace_outputs['direct_light'].squeeze(1)
        hit_depth[mask_final] = trace_outputs['depth'].unsqueeze(-1)
        if pipe.detach_indirect:
            visibility = visibility.detach()
            indirect_light = indirect_light.detach()

        # indirect light
        specular_light = direct_light * visibility + (1 - visibility) * indirect_light
        indirect_color = (1 - visibility) * indirect_light * render_alpha * specular_weight
    else:
        specular_light = direct_light

    # Compute specular color
    specular_raw = specular_light * render_alpha
    specular = specular_raw * specular_weight

    if indirect:
        extra_dict = {
            "visibility": visibility.permute(2, 0, 1),
            "indirect_light": indirect_light.permute(2, 0, 1),
            "direct_light": direct_light.permute(2, 0, 1),
            "hit_normal": hit_normal.permute(2, 0, 1),
            "dl2":dl2.permute(2, 0, 1),
            "hit_depth":hit_depth.permute(2,0,1),
            "indirect_color": indirect_color.permute(2, 0, 1)
        }
    else:
        extra_dict = None

    return diffuse.permute(2,0,1), specular.permute(2, 0, 1), extra_dict

def shade_glossysurfels_reflections(envmap: torch.Tensor, viewpoint_cam, albedo, HWK, R, T, normal_map, render_alpha, pipe=None, scaling_modifier=1.0,
                              metallic=None, roughness=None, pc=None, surf_depth=None, indirect_light_in=None):  # RT W2C
    global FG_LUT
    H, W, K = HWK
    rays_cam, rays_o = sample_camera_rays(HWK, R, T)
    w_o = -rays_cam
    rays_refl, NdotV = reflection(w_o, normal_map)
    rays_refl = safe_normalize(rays_refl)

    # Query BSDF
    fg_uv = torch.cat([NdotV, roughness], -1).clamp(0, 1)
    fg = dr.texture(FG_LUT, fg_uv.reshape(1, -1, 1, 2).contiguous(), filter_mode="linear",
                    boundary_mode="clamp").reshape(1, H, W, 2)
    # Compute direct light
    direct_light = envmap(rays_refl, roughness=roughness)
    diffuse = envmap(rays_refl, mode="diffuse")
    specular_weight = ((0.04 * (1 - metallic) + albedo * metallic) * fg[0][..., 0:1] + fg[0][..., 1:2])

    # visibility
    visibility = torch.ones_like(render_alpha)
    if indirect_light_in is not None: 
        indirect = True 
        spec = True
    else: 
        indirect = True 
        spec = False
    indirect_light = torch.zeros_like(albedo)
    hit_normal = torch.zeros_like(albedo)
    dl2 = torch.zeros_like(albedo)
    hit_depth = torch.zeros_like(metallic)
    if pc.gaussian_tracer is not None and indirect:
        mask_final = (render_alpha > 0)[..., 0]

        rays_cam, rays_o = sample_camera_rays_unnormalize(HWK, R, T)
        w_o = safe_normalize(-rays_cam)
        # import pdb;pdb.set_trace()
        rays_refl, _ = reflection(w_o, normal_map)
        rays_refl = safe_normalize(rays_refl)
        intersections = rays_o + surf_depth.permute(1, 2, 0) * rays_cam
        orig = intersections + rays_refl * pipe.light_t_min
        # import pdb;pdb.set_trace()
        positions = orig[mask_final].float().cuda()
        rays_refl = rays_refl[mask_final].float().cuda()

        trace_outputs = pc.trace(positions, rays_refl,
                                 camera_center=viewpoint_cam.camera_center, spec=spec)

        visibility[mask_final] = 1 - trace_outputs['alpha'].unsqueeze(-1)
        # visibility = torch.where(visibility < 0.1, torch.zeros_like(visibility), torch.ones_like(visibility))
        indirect_light[mask_final] = trace_outputs['color'].squeeze(1)
        hit_normal[mask_final] = trace_outputs['normal'].squeeze(1)
        dl2[mask_final] = trace_outputs['direct_light'].squeeze(1)
        hit_depth[mask_final] = trace_outputs['depth'].unsqueeze(-1)
        if pipe.detach_indirect:
            visibility = visibility.detach()
            indirect_light = indirect_light.detach()

        # indirect light
        specular_light = direct_light * visibility + (1 - visibility) * indirect_light
        indirect_color = (1 - visibility) * indirect_light * render_alpha * specular_weight
    else:
        specular_light = direct_light

    # Compute specular color
    specular_raw = specular_light * render_alpha
    specular = specular_raw * specular_weight

    if indirect:
        extra_dict = {
            "visibility": visibility.permute(2, 0, 1),
            "indirect_light": indirect_light.permute(2, 0, 1),
            "direct_light": direct_light.permute(2, 0, 1),
            "hit_normal": hit_normal.permute(2, 0, 1),
            "dl2":dl2.permute(2, 0, 1),
            "hit_depth":hit_depth.permute(2,0,1),
            "indirect_color": indirect_color.permute(2, 0, 1)
        }
    else:
        extra_dict = None

    return diffuse.permute(2,0,1), specular.permute(2, 0, 1), extra_dict


def get_specular_color_surfel(envmap: torch.Tensor, albedo, HWK, R, T, normal_map, render_alpha, scaling_modifier = 1.0, metallic = None, roughness = None, pc=None, surf_depth=None, indirect_light=None): #RT W2C
    global FG_LUT
    H,W,K = HWK
    rays_cam, rays_o = sample_camera_rays(HWK, R, T)
    w_o = -rays_cam
    rays_refl, NdotV = reflection(w_o, normal_map)
    rays_refl = safe_normalize(rays_refl)

    # Query BSDF
    fg_uv = torch.cat([NdotV, roughness], -1).clamp(0, 1) 
    fg = dr.texture(FG_LUT, fg_uv.reshape(1, -1, 1, 2).contiguous(), filter_mode="linear", boundary_mode="clamp").reshape(1, H, W, 2) 
    # Compute direct light
    direct_light = envmap(rays_refl, roughness=roughness)
    specular_weight = ((0.04 * (1 - metallic) + albedo * metallic) * fg[0][..., 0:1] + fg[0][..., 1:2]) 
    
    # visibility
    visibility = torch.ones_like(render_alpha)
    if pc.ray_tracer is not None and indirect_light is not None:
        mask = (render_alpha>0)[..., 0]
        rays_cam, rays_o = sample_camera_rays_unnormalize(HWK, R, T)
        w_o = safe_normalize(-rays_cam)
        # import pdb;pdb.set_trace() 
        rays_refl, _ = reflection(w_o, normal_map)
        rays_refl = safe_normalize(rays_refl)
        intersections = rays_o + surf_depth.permute(1, 2, 0) * rays_cam
        # import pdb;pdb.set_trace()
        _, _, depth = pc.ray_tracer.trace(intersections[mask], rays_refl[mask])
        visibility[mask] = (depth >= 10).float().unsqueeze(-1)
    
        # indirect light
        specular_light = direct_light * visibility + (1 - visibility) * indirect_light
        indirect_color = (1 - visibility) * indirect_light * render_alpha * specular_weight
    else:
        specular_light = direct_light
    
    # Compute specular color
    specular_raw = specular_light * render_alpha
    specular = specular_raw * specular_weight
    

    if indirect_light is not None:
        extra_dict = {
            "visibility": visibility.permute(2,0,1),
            "indirect_light": indirect_light.permute(2,0,1),
            "direct_light": direct_light.permute(2,0,1),
            "indirect_color": indirect_color.permute(2,0,1)
        } 
    else:
        extra_dict = None
        
    return specular.permute(2,0,1), extra_dict




def get_specular_color_surfel2(envmap: torch.Tensor, albedo, HWK, R, T, normal_map, render_alpha, scaling_modifier = 1.0, metallic = None, roughness = None, pc=None, surf_depth=None): #RT W2C
    H,W,K = HWK
    rays_cam, rays_o = sample_camera_rays(HWK, R, T)
    w_o = -rays_cam
    rays_refl, NdotV = reflection(w_o, normal_map)
    rays_refl = safe_normalize(rays_refl)

    direct_light = envmap(rays_refl)
    specular = direct_light
    
    return specular.permute(2,0,1)




def get_full_color_volume(envmap: torch.Tensor, xyz, albedo, HWK, R, T, normal_map, render_alpha, scaling_modifier = 1.0, metallic = None, roughness = None): #RT W2C
    global FG_LUT
    _, rays_o = sample_camera_rays(HWK, R, T)
    N, _ = normal_map.shape
    rays_o = rays_o.expand(N, -1)
    w_o = safe_normalize(rays_o - xyz)
    rays_refl, NdotV = reflection(w_o, normal_map)
    rays_refl = safe_normalize(rays_refl)

    # Query BSDF
    fg_uv = torch.cat([NdotV, roughness], -1).clamp(0, 1) # 计算BSDF参数
    # fg = dr.texture(FG_LUT, fg_uv.reshape(1, -1, 1, 2).contiguous(), filter_mode="linear", boundary_mode="clamp").reshape(1, H, W, 2) 
    fg_uv = fg_uv.unsqueeze(0).unsqueeze(2)  # [1, N, 1, 2]
    fg = dr.texture(FG_LUT, fg_uv, filter_mode="linear", boundary_mode="clamp").squeeze(2).squeeze(0)  # [N, 2]
    # Compute diffuse
    diffuse = envmap(normal_map, mode="diffuse") * (1-metallic) * albedo
    # Compute specular
    specular = envmap(rays_refl, roughness=roughness) * ((0.04 * (1 - metallic) + albedo * metallic) * fg[0][..., 0:1] + fg[0][..., 1:2]) 

    return diffuse, specular




def get_full_color_volume_indirect(envmap: torch.Tensor, xyz, albedo, HWK, R, T, normal_map, render_alpha, scaling_modifier = 1.0, metallic = None, roughness = None, pc=None, indirect_light=None): #RT W2C
    global FG_LUT
    _, rays_o = sample_camera_rays(HWK, R, T)
    N, _ = normal_map.shape
    rays_o = rays_o.expand(N, -1)
    w_o = safe_normalize(rays_o - xyz)
    rays_refl, NdotV = reflection(w_o, normal_map)
    rays_refl = safe_normalize(rays_refl)

    # visibility
    visibility = torch.ones_like(render_alpha)
    if pc.ray_tracer is not None:
        mask = (render_alpha>0).squeeze()
        intersections = xyz
        _, _, depth = pc.ray_tracer.trace(intersections[mask], rays_refl[mask])
        visibility[mask] = (depth >= 10).unsqueeze(1).float()

    # Query BSDF
    fg_uv = torch.cat([NdotV, roughness], -1).clamp(0, 1) 
    fg_uv = fg_uv.unsqueeze(0).unsqueeze(2)  # [1, N, 1, 2]
    fg = dr.texture(FG_LUT, fg_uv, filter_mode="linear", boundary_mode="clamp").squeeze(2).squeeze(0)  # [N, 2]
    # Compute diffuse
    diffuse = envmap(normal_map, mode="diffuse") * (1-metallic) * albedo
    # Compute specular
    direct_light = envmap(rays_refl, roughness=roughness) 
    specular_weight = ((0.04 * (1 - metallic) + albedo * metallic) * fg[0][..., 0:1] + fg[0][..., 1:2]) 
    specular_light = direct_light * visibility + (1 - visibility) * indirect_light
    specular = specular_light * specular_weight

    extra_dict = {
        "visibility": visibility,
        "direct_light": direct_light,
    }

    return diffuse, specular, extra_dict
