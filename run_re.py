import os

# scenes = ["angel","bell","cat","horse","luyu","potion","table_bell", "utah_teapot"]
# data_scenes = ["angel","bell","cat","horse","luyu","potion","tbell", "teapot"]
scenes = ["bell"]
data_scenes = ["bell"]
iters = ["50000", "45000", "50000", "45000", "50000", "45000", "50000", "45000"]
data_base_path='/root/autodl-fs/relight_gt'
data_render_path = '/root/autodl-tmp/ablation'
label = "envmap"

for idx, scene in enumerate(scenes):
    # cmd = f'python eval_relighting_glossy.py --source_path {data_base_path}  -c {data_render_path}/{data_scenes[idx]}/{label}/chkpnt{iters[idx]}.pth -e {scene}'
    # print(cmd)
    # os.system(cmd)
    cmd = f'python eval_relighting_glossy_rot.py --source_path {data_base_path}  -c /root/autodl-tmp/render/luyu/chkpnt50000.pth -e luyu'
    print(cmd)
    os.system(cmd)