import os

scenes = ["angel","bell","cat","horse","luyu","potion","table_bell", "utah_teapot"]
envs = ["corridor", "golf", "neon"]
data_base_path='/root/autodl-fs/relight_gt'

for scene in scenes:
    for env in envs:
        cmd = f'python nero2blender.py --path {data_base_path} --scene {scene}_{env}'
        print(cmd)
        os.system(cmd)