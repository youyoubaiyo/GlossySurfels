import os
import numpy as np
import math
import json
import glob
import argparse
import pickle
import shutil
from skimage.io import imread, imsave
import imageio.v3 as iio
from PIL import Image
import OpenEXR
import Imath

def read_pickle(pkl_path):
    with open(pkl_path, 'rb') as f:
        return pickle.load(f)
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', type=str, default="data/Nero/GlossySyntheticRelight", help="path to the GlossyBlender dataset")
    parser.add_argument('--scene', type=str, default="utah_teapot_neon", help="scene name")

    opt = parser.parse_args()

    root = os.path.join(opt.path, opt.scene)
    output_path = os.path.join(opt.path, opt.scene+"_blender")
    if not os.path.exists(output_path):
        os.makedirs(output_path, exist_ok=True)

    print(f'[INFO] Data from {root}')

    img_num = len(glob.glob(f'{root}/*.pkl'))
    print(img_num)
    img_ids = [str(k) for k in range(img_num)]
    cams = [read_pickle(f'{root}/{k}-camera.pkl') for k in range(img_num)]  # pose(3,4)  K(3,3)
    img_files = [f'{root}/{k}.png' for k in range(img_num)]

    # 假设 root 已定义
    exr_files = sorted(glob.glob(os.path.join(root, '*-depth0001.exr')))
    print(f"找到 {len(exr_files)} 个 EXR 深度图")

    for exr_path in exr_files:
        # 构造目标 PNG 路径
        base_name = os.path.basename(exr_path)
        new_name = base_name.replace('-depth0001.exr', '-depth.png')
        png_path = os.path.join(root, new_name)

        # --- 使用 OpenEXR 读取深度 ---
        try:
            exr_file = OpenEXR.InputFile(exr_path)
            header = exr_file.header()
            dw = header['dataWindow']
            w = dw.max.x - dw.min.x + 1
            h = dw.max.y - dw.min.y + 1

            # 尝试读取 'R' 通道（NeRF/3DGS 深度通常存于 R）
            # 如果失败，再尝试 'Y'（灰度通道）
            pt = Imath.PixelType(Imath.PixelType.FLOAT)
            try:
                channel_data = exr_file.channel('R', pt)
            except KeyError:
                channel_data = exr_file.channel('Y', pt)

            depth = np.frombuffer(channel_data, dtype=np.float32).reshape(h, w)

        except Exception as e:
            print(f"⚠️ 无法读取 {exr_path}: {e}")
            continue

        # --- 归一化到 [0, 1] ---
        d_min, d_max = depth.min(), depth.max()
        if d_max > d_min:
            depth_norm = (depth - d_min) / (d_max - d_min)
        else:
            depth_norm = np.zeros_like(depth)

        # --- 转为 uint8 并保存 PNG ---
        depth_uint16 = (np.clip(depth_norm, 0.0, 1.0) * 65535.0).astype(np.uint16)
        Image.fromarray(depth_uint16).save(png_path)

    depth_files = [f'{root}/{k}-depth.png' for k in range(img_num)]

    #test_ids, train_ids = read_pickle(os.path.join(opt.path, 'synthetic_split_128.pkl'))
    test_ids = list(range(img_num))

    # process 2 splits

    print(f'[INFO] Process test transforms')

    ids = test_ids
    split_imgs = [img_files[int(i)] for i in ids]
    split_cams = [cams[int(i)] for i in ids]

    frames = []
    for image, cam in zip(split_imgs, split_cams):
        w2c = np.array(cam[0].tolist()+[[0,0,0,1]])
        c2w = np.linalg.inv(w2c)
        c2w[:3, 1:3] *= -1  # opencv -> blender/opengl
        frames.append({
            'file_path': os.path.join("rgb", os.path.basename(image)).replace(".png",""),
            'transform_matrix': c2w.tolist(),
        })

    fl_x = float(split_cams[0][1][0,0])
    fl_y = float(split_cams[0][1][1,1])

    transforms = {
        'w': 800,
        'h': 800,
        'fl_x': fl_x,
        'fl_y': fl_y,
        'cx': 400,
        'cy': 400,
        'camera_angle_x': 2*np.arctan(400/fl_x),
        # 'aabb_scale': 2,
        'frames': frames,
    }

    # write json
    json_out_path = os.path.join(output_path, f'transforms_test.json')
    print(f'[INFO] write to {json_out_path}')
    with open(json_out_path, 'w') as f:
        json.dump(transforms, f, indent=2)
    
    # write imgs
    img_out_path = os.path.join(output_path, "rgb")
    if not os.path.exists(img_out_path):
        os.makedirs(img_out_path, exist_ok=True)
    print(f'[INFO] Process rgbs')
    print(f'[INFO] write to {img_out_path}')
    
    for img_id in img_ids:
        depth = imread(f'{root}/{img_id}-depth.png')
        depth = depth.astype(np.float32) / 65535 * 15
        mask = depth < 14.5
        mask = (mask[...,None] * 255).astype(np.uint8)

        image = imread(f'{root}/{img_id}.png')[..., :3]
        image = np.concatenate([image, mask], axis=-1)

        save_p = f'{img_out_path}/{img_id}.png'
        print(save_p)
        imsave(save_p, image)

    print("[INFO] Finished.")