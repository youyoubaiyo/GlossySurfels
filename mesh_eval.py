import argparse
import numpy as np
import trimesh
from scipy.spatial import cKDTree
import os
from pathlib import Path

def load_as_mesh(path: str) -> trimesh.Trimesh:
    obj = trimesh.load(path, force='mesh')
    if isinstance(obj, trimesh.Scene):
        # 合并 scene 里的所有几何
        obj = trimesh.util.concatenate([g for g in obj.geometry.values()])
    if not isinstance(obj, trimesh.Trimesh):
        raise TypeError(f"Failed to load as mesh: {path}")
    if obj.vertices.shape[0] == 0:
        raise ValueError(f"Empty mesh: {path}")
    return obj

def sample_surface_points(mesh: trimesh.Trimesh, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # trimesh 的采样内部也用随机，这里尽量固定随机性
    points, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return points.astype(np.float64)

def chamfer(p: np.ndarray, q: np.ndarray):
    """
    返回：
      cd_l2_sq: mean(||p-nn(q)||^2)+mean(||q-nn(p)||^2)
      cd_l2:    mean(||p-nn(q)||)  +mean(||q-nn(p)||)
      (以及两个方向的分量)
    """
    tree_q = cKDTree(q)
    d_p2q, _ = tree_q.query(p, k=1, workers=-1)
    tree_p = cKDTree(p)
    d_q2p, _ = tree_p.query(q, k=1, workers=-1)

    cd_l2 = float(d_p2q.mean() + d_q2p.mean())
    cd_l2_sq = float((d_p2q**2).mean() + (d_q2p**2).mean())
    return cd_l2_sq, cd_l2, float(d_p2q.mean()), float(d_q2p.mean())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="GT mesh .ply")
    ap.add_argument("--rec", required=True, help="Reconstructed mesh .ply")
    ap.add_argument("--n", type=int, default=200000, help="surface sample points per mesh")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    gt = load_as_mesh(args.gt)
    rec = load_as_mesh(args.rec)

    P = sample_surface_points(gt, args.n, seed=args.seed)
    Q = sample_surface_points(rec, args.n, seed=args.seed + 1)

    cd_l2_sq, cd_l2, p2q, q2p = chamfer(P, Q)

    print("=== Chamfer Distance (surface sampled) ===")
    print(f"samples per mesh: {args.n}")
    print(f"mean |p-nn(q)|      (GT->REC): {p2q}")
    print(f"mean |q-nn(p)|      (REC->GT): {q2p}")
    print(f"CD_L2      (sum of means):     {cd_l2}")
    print(f"CD_L2^2    (sum of mean sq):   {cd_l2_sq}")
    print("\nNote: units follow your mesh coordinate units (e.g., meters).")

if __name__ == "__main__":
    main()
import argparse
import numpy as np
import trimesh
from scipy.spatial import cKDTree

def load_as_mesh(path: str) -> trimesh.Trimesh:
    obj = trimesh.load(path, force='mesh')
    if isinstance(obj, trimesh.Scene):
        # 合并 scene 里的所有几何
        obj = trimesh.util.concatenate([g for g in obj.geometry.values()])
    if not isinstance(obj, trimesh.Trimesh):
        raise TypeError(f"Failed to load as mesh: {path}")
    if obj.vertices.shape[0] == 0:
        raise ValueError(f"Empty mesh: {path}")
    return obj

def sample_surface_points(mesh: trimesh.Trimesh, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # trimesh 的采样内部也用随机，这里尽量固定随机性
    points, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return points.astype(np.float64)

def chamfer(p: np.ndarray, q: np.ndarray):
    """
    返回：
      cd_l2_sq: mean(||p-nn(q)||^2)+mean(||q-nn(p)||^2)
      cd_l2:    mean(||p-nn(q)||)  +mean(||q-nn(p)||)
      (以及两个方向的分量)
    """
    tree_q = cKDTree(q)
    d_p2q, _ = tree_q.query(p, k=1, workers=-1)
    tree_p = cKDTree(p)
    d_q2p, _ = tree_p.query(q, k=1, workers=-1)

    cd_l2 = float(d_p2q.mean() + d_q2p.mean())
    cd_l2_sq = float((d_p2q**2).mean() + (d_q2p**2).mean())
    return cd_l2_sq, cd_l2, float(d_p2q.mean()), float(d_q2p.mean())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="GT mesh .ply")
    ap.add_argument("--rec", required=True, help="Reconstructed mesh .ply")
    ap.add_argument("--n", type=int, default=200000, help="surface sample points per mesh")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    gt = load_as_mesh(args.gt)
    rec = load_as_mesh(args.rec)

    P = sample_surface_points(gt, args.n, seed=args.seed)
    Q = sample_surface_points(rec, args.n, seed=args.seed + 1)

    cd_l2_sq, cd_l2, p2q, q2p = chamfer(P, Q)

    lines = []
    lines.append("=== Chamfer Distance (surface sampled) ===")
    lines.append(f"samples per mesh: {args.n}")
    lines.append(f"mean |p-nn(q)|      (GT->REC): {p2q}")
    lines.append(f"mean |q-nn(p)|      (REC->GT): {q2p}")
    lines.append(f"CD_L2      (sum of means):     {cd_l2}")
    lines.append(f"CD_L2^2    (sum of mean sq):   {cd_l2_sq}")
    lines.append("")
    lines.append("Note: units follow your mesh coordinate units (e.g., meters).")

    text = "\n".join(lines)

    # 写入 txt（覆盖写）
    with open(str(Path(args.rec).with_suffix(".txt")), "w", encoding="utf-8") as f:
        f.write(text + "\n")



if __name__ == "__main__":
    main()
