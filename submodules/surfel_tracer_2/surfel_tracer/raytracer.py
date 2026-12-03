import torch
from surfel_tracer import _C
import numpy as np
import nvdiffrast.torch as dr
import time
import torch.nn.functional as F
def now():
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    return time.perf_counter()

def reflection(w_o, normal):
    NdotV = torch.sum(w_o*normal, dim=-1, keepdim=True)
    w_k = 2*normal*NdotV - w_o
    return w_k, NdotV

def luminance(rgb):
    # rgb: [...,3]
    w = rgb.new_tensor([0.2126, 0.7152, 0.0722])
    return (rgb * w).sum(dim=-1, keepdim=True)

def safe_normalize(x: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    norm = torch.linalg.norm(x, dim=-1, keepdim=True)
    norm = torch.clamp(norm, min=eps)
    return x / norm

class _GaussianTrace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bvh, rays_o, rays_d, gs_idxs, means3D, opacity, ru, rv, normals, features, shs, alpha_min, transmittance_min, deg, back_culling):    
        color = torch.zeros_like(rays_o)
        normal = torch.zeros_like(rays_o)
        feature = torch.zeros(*rays_o.shape[:-1], features.shape[-1], device=rays_o.device, dtype=rays_o.dtype)
        depth = torch.zeros_like(rays_o[:, 0])
        alpha = torch.zeros_like(rays_o[:, 0])
        bvh.trace_forward(
            rays_o, rays_d, gs_idxs, means3D, opacity, ru, rv, normals, features, shs, 
            color, normal, feature, depth, alpha, 
            alpha_min, transmittance_min, deg, back_culling
        )
        
        ctx.alpha_min = alpha_min
        ctx.transmittance_min = transmittance_min
        ctx.deg = deg
        ctx.bvh = bvh
        ctx.back_culling = back_culling
        ctx.save_for_backward(rays_o, rays_d, gs_idxs, means3D, opacity, ru, rv, normals, features, shs, color, normal, feature, depth, alpha)
        return color, normal, feature, depth, alpha

    @staticmethod
    def backward(ctx, grad_out_color, grad_out_normal, grad_out_feature, grad_out_depth, grad_out_alpha):
        rays_o, rays_d, gs_idxs, means3D, opacity, ru, rv, normals, features, shs, color, normal, feature, depth, alpha = ctx.saved_tensors
        grad_rays_o = torch.zeros_like(rays_o)
        grad_rays_d = torch.zeros_like(rays_d)
        grad_means3D = torch.zeros_like(means3D)
        grad_opacity = torch.zeros_like(opacity)
        grad_ru = torch.zeros_like(ru)
        grad_rv = torch.zeros_like(rv)
        grad_normals = torch.zeros_like(normals)
        grad_features = torch.zeros_like(features)
        grad_shs = torch.zeros_like(shs)
        
        ctx.bvh.trace_backward(
            rays_o, rays_d, gs_idxs, means3D, opacity, ru, rv, normals, features, shs, 
            color, normal, feature, depth, alpha, 
            grad_rays_o, grad_rays_d, grad_means3D, grad_opacity, grad_ru, grad_rv, grad_normals, grad_features, grad_shs,
            grad_out_color, grad_out_normal, grad_out_feature, grad_out_depth, grad_out_alpha,
            ctx.alpha_min, ctx.transmittance_min, ctx.deg, ctx.back_culling
        )
        
        grads = (
            None,
            grad_rays_o,
            grad_rays_d,
            None,
            grad_means3D,
            grad_opacity,
            grad_ru,
            grad_rv,
            grad_normals,
            grad_features,
            grad_shs,
            None,
            None,
            None,
            None,
        )

        return grads


class GaussianTracer():
    def __init__(self, transmittance_min=0.001):
        self.impl = _C.create_gaussiantracer()
        self.transmittance_min = transmittance_min
        self.FG_LUT = torch.from_numpy(np.fromfile("assets/bsdf_256_256.bin", dtype=np.float32).reshape(1, 256, 256, 2)).cuda()
        
    def build_bvh(self, vertices_b, faces_b, gs_idxs):
        self.faces_b = faces_b
        self.gs_idxs = gs_idxs.int()
        self.impl.build_bvh(vertices_b[faces_b])

    def update_bvh(self, vertices_b, faces_b, gs_idxs):
        assert (self.faces_b == faces_b).all(), "Update bvh must keep the triangle id not change~"
        self.gs_idxs = gs_idxs.int()
        self.impl.update_bvh(vertices_b[faces_b])
        
    def trace(self, rays_o, rays_d, means3D, opacity, ru, rv, normals, features, shs, alpha_min, deg=3, back_culling=False):
        rays_o = rays_o.contiguous()
        rays_d = rays_d.contiguous()
        means3D = means3D.contiguous()
        opacity = opacity.contiguous()
        ru = ru.contiguous()
        rv = rv.contiguous()
        normals = normals.contiguous()
        if features is not None:
            features = features.contiguous()
        else:
            features = torch.zeros_like(means3D[:, :0])
        shs = shs.contiguous()

        prefix = rays_o.shape[:-1]
        rays_o = rays_o.view(-1, 3)
        rays_d = rays_d.view(-1, 3)

        B = rays_o.shape[0]
        mask = torch.zeros(B, dtype=torch.bool, device='cuda')
        self.impl.intersection_test(rays_o, rays_d, self.gs_idxs, means3D, opacity, ru, rv, normals, mask)
        color = torch.zeros(B, 3, dtype=torch.float32, device='cuda')
        normal = torch.zeros(B, 3, dtype=torch.float32, device='cuda')
        feature = torch.zeros(B, features.shape[-1], dtype=torch.float32, device='cuda')
        depth = torch.zeros(B, dtype=torch.float32, device='cuda')
        alpha = torch.zeros(B, dtype=torch.float32, device='cuda')
        
        rays_o_ = rays_o[mask]
        rays_d_ = rays_d[mask]
        if not rays_o_.shape[0] == 0:
            color[mask], normal[mask], feature[mask], depth[mask], alpha[mask] = _GaussianTrace.apply(self.impl, rays_o_, rays_d_, self.gs_idxs, means3D, opacity, ru, rv, normals, features, shs, alpha_min, self.transmittance_min, deg, back_culling)

        color = color.view(*prefix, 3)
        normal = normal.view(*prefix, 3)
        feature = feature.view(*prefix, features.shape[-1])
        depth = depth.view(*prefix)
        alpha = alpha.view(*prefix)
        
        return color, normal, feature, depth, alpha
    
    def trace_spec(self, rays_o, rays_d, means3D, opacity, ru, rv, normals, features, shs, alpha_min, deg=3, back_culling=False, double = False, envmap = None):
        rays_o = rays_o.contiguous()
        rays_d = rays_d.contiguous()
        means3D = means3D.contiguous()
        opacity = opacity.contiguous()
        ru = ru.contiguous()
        rv = rv.contiguous()
        normals = normals.contiguous()
        if features is not None:
            features = features.contiguous()
        else:
            features = torch.zeros_like(means3D[:, :0])
        shs = shs.contiguous()

        prefix = rays_o.shape[:-1]
        rays_o = rays_o.view(-1, 3)
        rays_d = rays_d.view(-1, 3)

        B = rays_o.shape[0]
        mask = torch.zeros(B, dtype=torch.bool, device='cuda')
        self.impl.intersection_test(rays_o, rays_d, self.gs_idxs, means3D, opacity, ru, rv, normals, mask)
        color = torch.zeros(B, 3, dtype=torch.float32, device='cuda')
        normal = torch.zeros(B, 3, dtype=torch.float32, device='cuda')
        feature = torch.zeros(B, features.shape[-1], dtype=torch.float32, device='cuda')
        depth = torch.zeros(B, dtype=torch.float32, device='cuda')
        alpha = torch.zeros(B, dtype=torch.float32, device='cuda')
        specular_color = torch.zeros(B, 3, dtype=torch.float32, device='cuda') 
        color2 = torch.zeros(B, 3, dtype=torch.float32, device='cuda')
        alpha2 = torch.zeros(B, dtype=torch.float32, device='cuda')
        
        rays_o_ = rays_o[mask]
        rays_d_ = rays_d[mask]
        if not rays_o_.shape[0] == 0:
            color[mask], normal[mask], feature[mask], depth[mask], alpha[mask] = _GaussianTrace.apply(self.impl, rays_o_, rays_d_, self.gs_idxs, means3D, opacity, ru, rv, normals, features, shs, alpha_min, self.transmittance_min, deg, back_culling)
        
        if envmap is not None:
            rays_d_ = safe_normalize(rays_d_)
            normal_safe_mask = safe_normalize(normal[mask])
            rays_refl, NdotV = reflection(-rays_d_, normal_safe_mask)
            rays_refl = safe_normalize(rays_refl)
            albedo = feature[:,0:3][mask]
            metallic = feature[:,3:4][mask]
            roughness = feature[:,4:5][mask]
            roughness = roughness.clamp(0.02, 1.0)
            fg_uv = torch.cat([NdotV, roughness], -1).clamp(0, 1)
            fg_uv = fg_uv.unsqueeze(0).unsqueeze(2)  # [1, N, 1, 2]
            direct_light = envmap.query(rays_refl.detach(), roughness=roughness)
            direct_light = torch.nan_to_num(direct_light, nan=0.0, posinf=0.0, neginf=0.0)
            with torch.no_grad():
                fg = dr.texture(self.FG_LUT, fg_uv, filter_mode="linear", boundary_mode="clamp").squeeze(2).squeeze(0)  # [N, 2]
            specular_weight = ((0.04 * (1 - metallic) + albedo * metallic) * fg[0][..., 0:1] + fg[0][..., 1:2])
            
            if double:
#                 alpha_safe = alpha.clamp(min=1e-6)
#                 depth = depth / alpha_safe
#                 depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)

#                 normal = F.normalize(normal, dim=-1, eps=1e-6)

#                 rays_o_2 = rays_o_ + rays_d_ * depth[mask].unsqueeze(-1)
#                 rays_o_2 = rays_o_2 + rays_refl * 0.05

#                 C = rays_o_2.shape[0]
#                 mask2 = torch.zeros(C, dtype=torch.bool, device='cuda')
#                 self.impl.intersection_test(rays_o_2, rays_refl, self.gs_idxs, means3D, opacity, ru, rv, normals, mask2)
#                 torch.cuda.synchronize()

#                 rays_o_2_ = rays_o_2[mask2].contiguous().float()
#                 rays_d_2_ = rays_refl[mask2].contiguous().float()

#                 if rays_o_2_.numel() > 0:
#                     c2, n2, f2, d2, a2 = _GaussianTrace.apply(
#                         self.impl, rays_o_2_, rays_d_2_,
#                         self.gs_idxs,
#                         means3D.contiguous().float(),
#                         opacity.contiguous().float(),
#                         ru.contiguous().float(),
#                         rv.contiguous().float(),
#                         normals.contiguous().float(),
#                         features.contiguous().float(),
#                         shs.contiguous(),
#                         alpha_min, self.transmittance_min, deg, back_culling
#                     )
#                     torch.cuda.synchronize()
#                     idx1 = mask.nonzero(as_tuple=True)[0]
#                     idx2 = mask2.nonzero(as_tuple=True)[0]
#                     idx  = idx1[idx2]                     # 原空间索引

#                     color2[idx] = c2
#                     alpha2[idx] = a2

#                 # 后处理也要安全：避免 alpha2=0 除法
#                 alpha2_safe = alpha2.clamp(min=1e-6)
#                 color2 = torch.where(alpha2_safe.unsqueeze(-1) < 0.97, color2, color2 / alpha2_safe.unsqueeze(-1))
#                 alpha2 = torch.where(alpha2 < 0.97, alpha2, torch.ones_like(alpha2))

                depth = depth / alpha
                depth = torch.nan_to_num(depth, 0, 0)
                normal = safe_normalize(normal)
                rays_o_2 = rays_o_ + rays_d_ * depth[mask].unsqueeze(-1)
                rays_o_2 = rays_o_2 + rays_refl * 0.05
                C = rays_o_2.shape[0]
                mask2 = torch.zeros(C, dtype=torch.bool, device='cuda')
                self.impl.intersection_test(rays_o_2, rays_refl, self.gs_idxs, means3D, opacity, ru, rv, normals, mask2)
                rays_o_2_ = rays_o_2[mask2]
                rays_d_2_ = rays_refl[mask2]
                if not rays_o_2_.shape[0] == 0:
                    color2[mask][mask2], _, _, _, alpha2[mask][mask2] = _GaussianTrace.apply(self.impl, rays_o_2_, rays_d_2_, self.gs_idxs, means3D, opacity, ru, rv, normals, features, shs, alpha_min, self.transmittance_min, deg, back_culling)
                color2 = torch.where(alpha2.unsqueeze(-1) < 0.97, color2, color2 / alpha2.unsqueeze(-1))
                alpha2 = torch.where(alpha2 < 0.97, alpha2, torch.ones_like(alpha2))
                visibility = (1 - alpha2).unsqueeze(-1)
                specular_color[mask] = (direct_light * visibility[mask] + (1 - visibility[mask]) * color2[mask]) * specular_weight
            else:
                specular_color[mask] = direct_light * specular_weight
                
#             eps = 1e-6
#             YA = luminance(color[mask])
#             YB = luminance(specular_color[mask])
#             ratio = (YA / (YB + eps))   # 你可以把4调大/调小
#             eta = 0.2                      # 0.2~0.6
#             s = (1 - eta) + eta * ratio
#             s = s.clamp(0.5, 3.0)
#             B_match = YB * s 
#             w = torch.sigmoid( 10.0 * (0.25 - roughness) ) * torch.sigmoid( 6.0 * (metallic - 0.02))
#             w = w * torch.sigmoid(8.0 * (YA - 0.02))
#             delta = B_match - color[mask]
#             delta = torch.clamp(delta, min=0.0)
#             C = color[mask] + w * delta
#             C = C.clamp(0.0, 1.0)
            
#             color[mask] = C
            color[mask] = specular_color[mask] + color[mask]
        
        color = color.view(*prefix, 3)
        normal = normal.view(*prefix, 3)
        feature = feature.view(*prefix, features.shape[-1])
        depth = depth.view(*prefix)
        alpha = alpha.view(*prefix)
        # specular_color
        return color, normal, feature, depth, alpha, specular_color