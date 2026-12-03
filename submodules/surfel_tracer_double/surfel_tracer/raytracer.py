import torch
from surfel_tracer import _C
import time
import numpy as np
import nvdiffrast.torch as dr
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

def soft_compress(x, max_val=1.0, eps=1e-6):
    # 平滑软上界：不会像 hard clamp 那样梯度直接断掉
    return max_val * x / (max_val + x + eps)

def spawn_secondary_rays(
    rays_d_hit, normal_hit, feature_hit,  # [Nh,3], [Nh,3], [Nh,F]
    alpha_hit, color_hit, light_hit,       # [Nh], [Nh,3], [Nh,3]
    bounce: int,
    mode: str = "reflect",                 # reflect / refract / diffuse / mixture ...
    eps: float = 1e-4,
):
    """
    返回:
      rays_d_next: [Nh,3]
      throughput_mul: [Nh,1] or [Nh,3]  (建议RGB throughput)
      continue_mask: [Nh] bool (哪些命中的光线还要继续往下追踪)
    """
    # 默认：做纯镜面反射（你可以替换成 GGX、Lambert、MIS 等）
    v = -rays_d_hit  # view dir (point->camera) or opposite depending your convention
    n = torch.nn.functional.normalize(normal_hit, dim=-1)

    # reflect: r = d - 2*(d·n)*n  (这里 d 是 ray direction)
    d = torch.nn.functional.normalize(rays_d_hit, dim=-1)
    dn = (d * n).sum(-1, keepdim=True)
    r = d - 2.0 * dn * n
    r = torch.nn.functional.normalize(r, dim=-1)

    # throughput：这里随便给个例子：把 (1-alpha) 当作“继续传播的概率”
    # 真实情况一般是 throughput *= BRDF * cos / pdf，并可加 Russian Roulette
    roughness = feature_hit[:,0:1]
    metallic = feature_hit[:,1:2]
    throughput_mul = metallic * (1.0 - roughness).clamp(0, 1)  # [Nh,1]

    # continue：alpha 太大就终止（你也可以用 RR）
    continue_mask = (alpha_hit > 0.95)

    return r.cuda(), throughput_mul.cuda(), continue_mask.cuda()

def fuse_specular_noquantile_mean_inplace(
    color, specular_color, mask,
    chunk=200_000,
    eps=1e-6,
    max_gain=6.0,
    strength=1.0,
    compress_max=1.0,
    sample_n=50_000,   # 抽样估计 gain，更稳更省
):
    """
    color/specular_color: [H,W,3] 或 [N,3]
    mask: [H,W] 或 [N] bool
    直接 in-place 修改 color，显存最省
    """
    device = color.device
    flat_c = color.view(-1, 3)
    flat_s = specular_color.view(-1, 3)

    idx = mask.flatten().nonzero(as_tuple=True)[0]
    M = idx.numel()
    if M == 0:
        return color

    # ---- 1) 估计曝光 gain：不用 quantile，用均值（可抽样）----
    if sample_n is not None and sample_n < M:
        sid = idx[torch.randint(0, M, (sample_n,), device=device)]
    else:
        sid = idx

    c_s = flat_c[sid]
    s_s = flat_s[sid]
    Yc_s = luminance(c_s).clamp(min=0.0)
    Ys_s = luminance(s_s).clamp(min=0.0)

    bright = Ys_s > Yc_s
    if bright.sum() == 0:
        return color

    # 让 specular 的平均亮度对齐到 color 的平均亮度（在高光候选上）
    Yc_ref = Yc_s[bright].mean().clamp(min=eps)
    Ys_ref = Ys_s[bright].mean().clamp(min=eps)
    gain = (Yc_ref / Ys_ref).clamp(min=1.0, max=max_gain)

    # ---- 2) 分块融合：只在 Ys>Yc 的像素加正增量 ----
    for start in range(0, M, chunk):
        ids = idx[start:start + chunk]
        c = flat_c[ids]
        s = flat_s[ids]

        Yc = luminance(c).clamp(min=0.0)
        Ys = luminance(s).clamp(min=0.0)

        # 保险：如果是 [K,1]，压成 [K]
        if Yc.dim() == 2 and Yc.shape[-1] == 1:
            Yc = Yc.squeeze(-1)
        if Ys.dim() == 2 and Ys.shape[-1] == 1:
            Ys = Ys.squeeze(-1)

        m = (Ys > Yc)   # [K]
        if not m.any():
            continue

        s_adj = s[m] * gain                       # [Km,3]
        Ys_adj = luminance(s_adj).clamp(min=0.0)  # [Km]
        if Ys_adj.dim() == 2 and Ys_adj.shape[-1] == 1:
            Ys_adj = Ys_adj.squeeze(-1)

        delta_Y = (Ys_adj - Yc[m]).clamp(min=0.0) # [Km]
        s_dir = s_adj / (Ys_adj[:, None] + eps)   # [Km,3]
        add_rgb = delta_Y[:, None] * s_dir * strength


        fused = c[m] + add_rgb
        fused = soft_compress(fused, max_val=compress_max, eps=eps).clamp(0.0, 1.0)

        c[m] = fused
        flat_c[ids] = c

    return color

class _GaussianTrace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bvh, rays_o, rays_d, gs_idxs, means3D, opacity, ru, rv, normals, features, shs, light_shs, alpha_min, transmittance_min, deg, back_culling):    
        color = torch.zeros_like(rays_o)
        light = torch.zeros_like(rays_o)
        normal = torch.zeros_like(rays_o)
        feature = torch.zeros(*rays_o.shape[:-1], features.shape[-1], device=rays_o.device, dtype=rays_o.dtype)
        depth = torch.zeros_like(rays_o[:, 0])
        alpha = torch.zeros_like(rays_o[:, 0])
        bvh.trace_forward(
            rays_o, rays_d, gs_idxs, means3D, opacity, ru, rv, normals, features, shs, light_shs,
            color, light, normal, feature, depth, alpha, 
            alpha_min, transmittance_min, deg, back_culling
        )
        
        ctx.alpha_min = alpha_min
        ctx.transmittance_min = transmittance_min
        ctx.deg = deg
        ctx.bvh = bvh
        ctx.back_culling = back_culling
        ctx.save_for_backward(rays_o, rays_d, gs_idxs, means3D, opacity, ru, rv, normals, features, shs, light_shs, color, light, normal, feature, depth, alpha)
        return color, light, normal, feature, depth, alpha

    @staticmethod
    def backward(ctx, grad_out_color, grad_out_light, grad_out_normal, grad_out_feature, grad_out_depth, grad_out_alpha):
        rays_o, rays_d, gs_idxs, means3D, opacity, ru, rv, normals, features, shs, light_shs, color, light, normal, feature, depth, alpha = ctx.saved_tensors
        grad_rays_o = torch.zeros_like(rays_o)
        grad_rays_d = torch.zeros_like(rays_d)
        grad_means3D = torch.zeros_like(means3D)
        grad_opacity = torch.zeros_like(opacity)
        grad_ru = torch.zeros_like(ru)
        grad_rv = torch.zeros_like(rv)
        grad_normals = torch.zeros_like(normals)
        grad_features = torch.zeros_like(features)
        grad_shs = torch.zeros_like(shs)
        grad_light_shs = torch.zeros_like(light_shs)
        
        ctx.bvh.trace_backward(
            rays_o, rays_d, gs_idxs, means3D, opacity, ru, rv, normals, features, shs, light_shs,
            color, light, normal, feature, depth, alpha, 
            grad_rays_o, grad_rays_d, grad_means3D, grad_opacity, grad_ru, grad_rv, grad_normals, grad_features, grad_shs, grad_light_shs,
            grad_out_color, grad_out_light, grad_out_normal, grad_out_feature, grad_out_depth, grad_out_alpha,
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
            grad_light_shs,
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
    
    def multi_trace(
        self,
        rays_o, rays_d,
        means3D, opacity, ru, rv, normals,
        shs, light_shs,
        features=None,
        alpha_min=0.01,
        deg=3,
        back_culling=False,
        max_bounces=2,
        eps=1e-4,
        mode="reflect",
    ):
        # --------- contiguous & default features ----------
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
            features = torch.zeros_like(means3D[:, :0])  # [N,0]

        shs = shs.contiguous()
        light_shs = light_shs.contiguous()

        prefix = rays_o.shape[:-1]
        rays_o = rays_o.view(-1, 3)
        rays_d = rays_d.view(-1, 3)
        B = rays_o.shape[0]

        # --------- outputs (final accumulated) ----------
        out_color   = torch.zeros(B, 3, device='cuda', dtype=torch.float32)
        out_light   = torch.zeros(B, 3, device='cuda', dtype=torch.float32)
        out_normal  = torch.zeros(B, 3, device='cuda', dtype=torch.float32)
        out_feature = torch.zeros(B, features.shape[-1], device='cuda', dtype=torch.float32)
        out_depth   = torch.zeros(B, device='cuda', dtype=torch.float32)
        out_alpha   = torch.zeros(B, device='cuda', dtype=torch.float32)

        # 路径 throughput（RGB 或 1 通道都行；RGB 更通用）
        throughput = torch.ones(B, 3, device='cuda', dtype=torch.float32)

        # 当前要追踪的 rays（会被 bounce 更新）
        cur_o = rays_o
        cur_d = rays_d

        # active mask：哪些像素/射线还在追踪
        active = torch.ones(B, device='cuda', dtype=torch.bool)

        # ------------------------------------------------------------
        # 多重追踪主循环：可控上限 max_bounces
        # ------------------------------------------------------------
        for bounce in range(max_bounces):
            if not active.any():
                break

            # 对 active rays 做一次相交测试
            hit_mask = torch.zeros(B, dtype=torch.bool, device='cuda')
            # intersection_test 只写 hit_mask=True/False（你原来就是这样）
            self.impl.intersection_test(
                cur_o, cur_d,
                self.gs_idxs, means3D, opacity, ru, rv, normals,
                hit_mask
            )
            hit_mask = hit_mask & active

            if not hit_mask.any():
                # active rays 全 miss，结束
                break

            # 命中子集
            o_hit = cur_o[hit_mask]
            d_hit = cur_d[hit_mask]

            # 本 bounce 的输出缓存（只填 hit 子集）
            color_b   = torch.zeros((o_hit.shape[0], 3), device='cuda', dtype=torch.float32)
            light_b   = torch.zeros((o_hit.shape[0], 3), device='cuda', dtype=torch.float32)
            normal_b  = torch.zeros((o_hit.shape[0], 3), device='cuda', dtype=torch.float32)
            feat_b    = torch.zeros((o_hit.shape[0], features.shape[-1]), device='cuda', dtype=torch.float32)
            depth_b   = torch.zeros((o_hit.shape[0],), device='cuda', dtype=torch.float32)
            alpha_b   = torch.zeros((o_hit.shape[0],), device='cuda', dtype=torch.float32)

            # 核心：一次 trace（和你单次版本一致）
            color_b, light_b, normal_b, feat_b, depth_b, alpha_b = _GaussianTrace.apply(
                self.impl,
                o_hit, d_hit,
                self.gs_idxs,
                means3D, opacity, ru, rv, normals,
                features, shs, light_shs,
                alpha_min, self.transmittance_min,
                deg, back_culling
            )

            # --------------------------------------------------------
            # 把本次 bounce 的 radiance 累加到最终输出（关键）
            # 你也可以只累计 color 或 light，看你渲染定义
            # --------------------------------------------------------
            tp_hit = throughput[hit_mask]  # [Nh,3]
            out_color[hit_mask] += color_b
            out_light[hit_mask] += light_b

            # 记录“第一次命中”的几何信息（常见做法）
            first_hit = (out_alpha[hit_mask] == 0)
            if first_hit.any():
                idx = torch.nonzero(hit_mask, as_tuple=False).squeeze(-1)
                idx_first = idx[first_hit]
                out_normal[idx_first]  = normal_b[first_hit]
                out_feature[idx_first] = feat_b[first_hit]
                out_depth[idx_first]   = depth_b[first_hit]
                out_alpha[idx_first]   = alpha_b[first_hit]

            # --------------------------------------------------------
            # 生成下一跳射线 + 更新 throughput + 更新 active
            # --------------------------------------------------------
            # 计算 hit 点位置：p = o + d * depth
            # depth_b 是沿 ray 的距离（按你的实现习惯）
            p_hit = o_hit + d_hit * depth_b.unsqueeze(-1)

            # 防自交偏移（沿法线或沿射线都可）
            n_hit = torch.nn.functional.normalize(normal_b, dim=-1)
            o_next = p_hit + n_hit * eps

            d_next, tp_mul, cont_mask = spawn_secondary_rays(
                d_hit, normal_b, feat_b,
                alpha_b, color_b, light_b,
                bounce=bounce,
                mode=mode,
                eps=eps,
            )

            # 更新 throughput（只对 hit 子集）
            # tp_mul 允许是 [Nh,1] 或 [Nh,3]
            if tp_mul.shape[-1] == 1:
                tp_mul = tp_mul.expand(-1, 3)
            throughput[hit_mask] = throughput[hit_mask] * tp_mul

            # 把下一跳的 o/d 写回整批（只更新 hit 子集）
            cur_o = cur_o.clone()
            cur_d = cur_d.clone()
            cur_o[hit_mask] = o_next
            cur_d[hit_mask] = d_next

            # 终止条件：cont_mask + throughput 太小
            # （你也可以加 Russian roulette）
            tp_norm = throughput[hit_mask].abs().sum(-1)  # [Nh]
            cont_mask = cont_mask & (tp_norm > 0.01)

            # 更新 active：hit 但不继续的，置 False；没 hit 的也置 False（本 bounce 就断了）
            new_active = active.clone()
            new_active[hit_mask] = cont_mask
            new_active[active & (~hit_mask)] = False
            active = new_active

        # reshape 回 prefix
        out_color   = out_color.view(*prefix, 3)
        out_light   = out_light.view(*prefix, 3)
        out_normal  = out_normal.view(*prefix, 3)
        out_feature = out_feature.view(*prefix, features.shape[-1])
        out_depth   = out_depth.view(*prefix)
        out_alpha   = out_alpha.view(*prefix)

        return out_color, out_normal, out_feature, out_depth, out_alpha, out_light
    
    def trace(self, rays_o, rays_d, means3D, opacity, ru, rv, normals, features, shs, light_shs, alpha_min, deg=3, back_culling=False, double = False):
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
        light_shs = light_shs.contiguous()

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
        light = torch.zeros(B, 3, dtype=torch.float32, device='cuda') 
        specular_color = torch.zeros(B, 3, dtype=torch.float32, device='cuda') 
        color2 = torch.zeros(B, 3, dtype=torch.float32, device='cuda')
        light2 = torch.zeros(B, 3, dtype=torch.float32, device='cuda')
        alpha2 = torch.zeros(B, dtype=torch.float32, device='cuda')
        
        rays_o_ = rays_o[mask]
        rays_d_ = rays_d[mask]
        if not rays_o_.shape[0] == 0:
            color[mask], light[mask], normal[mask], feature[mask], depth[mask], alpha[mask] = _GaussianTrace.apply(self.impl, rays_o_, rays_d_, self.gs_idxs, means3D, opacity, ru, rv, normals, features, shs, light_shs, alpha_min, self.transmittance_min, deg, back_culling)
        
        
        # color[mask] = color[mask] + light[mask]
        if double:
            rays_d_ = safe_normalize(rays_d_)
            normal_safe_mask = safe_normalize(normal[mask])
            rays_refl, NdotV = reflection(-rays_d_, normal_safe_mask)
            rays_refl = safe_normalize(rays_refl)
            albedo = feature[:,0:3][mask]
            metallic = feature[:,3:4][mask]
            roughness = feature[:,4:5][mask]
            fg_uv = torch.cat([NdotV, roughness], -1).clamp(0, 1)
            fg_uv = fg_uv.unsqueeze(0).unsqueeze(2)  # [1, N, 1, 2]
            with torch.no_grad():
                fg = dr.texture(self.FG_LUT, fg_uv, filter_mode="linear", boundary_mode="clamp").squeeze(2).squeeze(0)  # [N, 2]
            specular_weight = ((0.04 * (1 - metallic) + albedo * metallic) * fg[0][..., 0:1] + fg[0][..., 1:2])
            color[mask] = color[mask] + light[mask] * specular_weight
            
#         if double:
            
#             rays_d_ = safe_normalize(rays_d_)
#             normal_safe_mask = safe_normalize(normal[mask])
#             rays_refl, NdotV = reflection(-rays_d_, normal_safe_mask)
#             rays_refl = safe_normalize(rays_refl)
#             with torch.no_grad():
#                 albedo = feature[:,0:3][mask]
#                 metallic = feature[:,3:4][mask]
#                 roughness = feature[:,4:5][mask]
#                 fg_uv = torch.cat([NdotV, roughness], -1).clamp(0, 1)
#                 fg_uv = fg_uv.unsqueeze(0).unsqueeze(2)  # [1, N, 1, 2]
#                 fg = dr.texture(self.FG_LUT, fg_uv, filter_mode="linear", boundary_mode="clamp").squeeze(2).squeeze(0)  # [N, 2]
#                 specular_weight = ((0.04 * (1 - metallic) + albedo * metallic) * fg[0][..., 0:1] + fg[0][..., 1:2])
            
#             depth = depth / alpha
#             depth = torch.nan_to_num(depth, 0, 0)
#             normal = safe_normalize(normal)
#             rays_o_2 = rays_o_ + rays_d_ * depth[mask].unsqueeze(-1)
#             rays_o_2 = rays_o_2 + rays_refl * 0.03
#             C = rays_o_2.shape[0]
#             mask2 = torch.zeros(C, dtype=torch.bool, device='cuda')
#             self.impl.intersection_test(rays_o_2, rays_refl, self.gs_idxs, means3D, opacity, ru, rv, normals, mask2)
#             rays_o_2_ = rays_o_2[mask2]
#             rays_d_2_ = rays_refl[mask2]
#             if not rays_o_2_.shape[0] == 0:
#                 color2[mask][mask2], light2[mask][mask2], _, _, _, alpha2[mask][mask2] = _GaussianTrace.apply(self.impl, rays_o_2_, rays_d_2_, self.gs_idxs, means3D, opacity, ru, rv, normals, features, shs, light_shs, alpha_min, self.transmittance_min, deg, back_culling)
#             color2 = torch.where(alpha2.unsqueeze(-1) < 0.97, color2, color2 / alpha2.unsqueeze(-1))
#             light2 = torch.where(alpha2.unsqueeze(-1) < 0.97, light2, light2 / alpha2.unsqueeze(-1))
#             alpha2 = torch.where(alpha2 < 0.97, alpha2, torch.ones_like(alpha2))
#             # visibility = (1 - alpha2).unsqueeze(-1)
#             specular_color[mask] = (color2[mask] + light2[mask]) * specular_weight
#         if envmap is not None:
#             rays_d_ = safe_normalize(rays_d_)
#             normal_safe_mask = safe_normalize(normal[mask])
#             rays_refl, NdotV = reflection(-rays_d_, normal_safe_mask)
#             rays_refl = safe_normalize(rays_refl)
#             albedo = feature[:,0:3][mask]
#             metallic = feature[:,3:4][mask]
#             roughness = feature[:,4:5][mask]
#             roughness = roughness.clamp(0.02, 1.0)
#             fg_uv = torch.cat([NdotV, roughness], -1).clamp(0, 1)
#             fg_uv = fg_uv.unsqueeze(0).unsqueeze(2)  # [1, N, 1, 2]
#             with torch.no_grad():
#                 direct_light = envmap(rays_refl, roughness=roughness)
#                 direct_light = torch.nan_to_num(direct_light, nan=0.0, posinf=0.0, neginf=0.0)
#                 fg = dr.texture(self.FG_LUT, fg_uv, filter_mode="linear", boundary_mode="clamp").squeeze(2).squeeze(0)  # [N, 2]
#                 specular_weight = ((0.04 * (1 - metallic) + albedo * metallic) * fg[0][..., 0:1] + fg[0][..., 1:2])
#                 specular_color[mask] = direct_light * specular_weight * alpha[mask].unsqueeze(-1)
#                 # color = fuse_specular_noquantile_mean_inplace(color=color,
#                 #     specular_color=specular_color,
#                 #     mask=mask
#                 # )
#                 eps = 1e-6
#                 YA = luminance(color[mask])
#                 YB = luminance(direct_light * specular_weight * alpha[mask].unsqueeze(-1))
#                 ratio = (YA.mean().clamp(min=eps) / (YB.mean().clamp(min=eps) + eps)).clamp(min=0.0, max=4.0)   # 你可以把4调大/调小
           
#                 B_match =  ((YB * ratio) / YA).clamp(min = 1.0, max = 3.0)
                
            
#         # if double:
#         #     rays_d_ = safe_normalize(rays_d_)
#         #     normal_safe_mask = safe_normalize(normal[mask])
#         #     rays_refl, NdotV = reflection(-rays_d_, normal_safe_mask)
#         #     rays_refl = safe_normalize(rays_refl)
#         #     albedo = feature[:,0:3][mask]
#         #     metallic = feature[:,3:4][mask]
#         #     roughness = feature[:,4:5][mask]
#         #     roughness = roughness.clamp(0.02, 1.0)
#         #     fg_uv = torch.cat([NdotV, roughness], -1).clamp(0, 1)
#         #     fg_uv = fg_uv.unsqueeze(0).unsqueeze(2)  # [1, N, 1, 2]
#         #     with torch.no_grad():
#         #         fg = dr.texture(self.FG_LUT, fg_uv, filter_mode="linear", boundary_mode="clamp").squeeze(2).squeeze(0)  # [N, 2]
#         #     specular_weight = ((0.04 * (1 - metallic) + albedo * metallic) * fg[0][..., 0:1] + fg[0][..., 1:2])
#         #     depth = depth / alpha
#         #     depth = torch.nan_to_num(depth, 0, 0)
#         #     normal = safe_normalize(normal)
#         #     rays_o_2 = rays_o_ + rays_d_ * depth[mask].unsqueeze(-1)
#         #     rays_o_2 = rays_o_2 + rays_refl * 0.03
#         #     C = rays_o_2.shape[0]
#         #     mask2 = torch.zeros(C, dtype=torch.bool, device='cuda')
#         #     self.impl.intersection_test(rays_o_2, rays_refl, self.gs_idxs, means3D, opacity, ru, rv, normals, mask2)
#         #     rays_o_2_ = rays_o_2[mask2]
#         #     rays_d_2_ = rays_refl[mask2]
#         #     if not rays_o_2_.shape[0] == 0:
#         #         color2[mask][mask2], light2[mask][mask2], _, _, _, alpha2[mask][mask2] = _GaussianTrace.apply(self.impl, rays_o_2_, rays_d_2_, self.gs_idxs, means3D, opacity, ru, rv, normals, features, shs, light_shs, alpha_min, self.transmittance_min, deg, back_culling)
#         #     color2 = torch.where(alpha2.unsqueeze(-1) < 0.97, color2, color2 / alpha2.unsqueeze(-1))
#         #     light2 = torch.where(alpha2.unsqueeze(-1) < 0.97, light2, light2 / alpha2.unsqueeze(-1))
#         #     alpha2 = torch.where(alpha2 < 0.97, alpha2, torch.ones_like(alpha2))
#         #     # visibility = (1 - alpha2).unsqueeze(-1)
#         #     specular_color[mask] = (color2[mask] + light2[mask]) * specular_weight

#             C = color[mask] * B_match.detach()
#             C = C.clamp(0.0, 1.0)
            
#             color[mask] = C
        
        color = color.view(*prefix, 3)
        normal = normal.view(*prefix, 3)
        feature = feature.view(*prefix, features.shape[-1])
        depth = depth.view(*prefix)
        alpha = alpha.view(*prefix)
        specular_color = specular_color.view(*prefix, 3)
        # color2 = color2.view(*prefix, 3)
        
        return color, normal, feature, depth, alpha, light