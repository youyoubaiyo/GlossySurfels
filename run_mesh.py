import os

scenes = ["angel","bell","cat","horse","luyu","potion","tbell", "teapot"]
# # scenes = ["bell"]
iters = ["50000", "45000", "50000", "45000", "50000", "45000", "50000", "45000"]
# scenes = ["cat"]
# scenes = ["ball", "car", "coffee", "helmet", "teapot", "toaster"]
scenes = ["teapot"]
# iters = ["45000"]
data_base_path='/root/autodl-fs/shiny'
data_render_path = '/root/autodl-tmp/ablation'
mesh_path = '/root/autodl-fs/glossy_mesh'
label = "envmap"

cmd = f'python eval_mesh_glossy.py --source_path /root/autodl-fs/glossy/bell_blender  -c /root/submit/IRGS/bell_256/chkpnt50000.pth -e bell'
print(cmd)
os.system(cmd)
    
cmd = f'python mesh_eval.py --gt {mesh_path}/bell.ply --rec /root/submit/IRGS/bell_256/test_mesh/bell/tsdf_fusion.ply --n 200000'
print(cmd)
os.system(cmd)

# for idx, scene in enumerate(scenes):
    
#     cmd = f'python eval_mesh_glossy.py --source_path {data_base_path}/{scene}_blender  -c {data_render_path}/{scene}/{label}/chkpnt{iters[idx]}.pth -e {scene}'
#     print(cmd)
#     os.system(cmd)
    
#     cmd = f'python mesh_eval.py --gt {mesh_path}/{scene}.ply --rec {data_render_path}/{scene}/{label}/test_mesh/{scene}/tsdf_fusion.ply --n 200000'
#     print(cmd)
#     os.system(cmd)
#     cmd = f'python plot_light.py --source_path {data_base_path}/{scene}_blender  -c /root/autodl-tmp/render/{scene}/chkpnt45000.pth -e {scene} --eval'
#     print(cmd)
#     os.system(cmd)
#     cmd = f'python plot_video_relighting.py --source_path {data_base_path}/{scene}_blender  -c /root/autodl-tmp/render/{scene}/chkpnt{iters[idx]}.pth -e {scene} --eval'
#     print(cmd)
#     os.system(cmd)
#     cmd = f'python plot_video.py --source_path {data_base_path}/{scene}  -c /root/autodl-tmp/render/{scene}/chkpnt45000.pth -e {scene} --eval'
#     print(cmd)
#     os.system(cmd)
    
#     cmd = f'python plot_video.py --source_path {data_base_path}/{scene}  -c /root/autodl-tmp/render/teapot_shiny/chkpnt45000.pth -e {scene} --eval'
#     print(cmd)
#     os.system(cmd)
    
#     cmd = f'python mesh_eval.py --gt {mesh_path}/{scene}.ply --rec /root/autodl-tmp/ablation_bell/ablation/tracing/bell_trace/test_mesh/{scene}/tsdf_fusion.ply --n 200000'
#     print(cmd)
#     os.system(cmd)