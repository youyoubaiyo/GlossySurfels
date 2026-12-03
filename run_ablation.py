import os

scenes = ["cat","luyu","potion","tbell", "teapot"]
# iters = ["50000", "45000", "50000", "45000", "50000", "45000", "50000", "45000"]
prior = [True, False, False, True, True]
data_base_path='/root/autodl-fs/glossy'
data_save_path = '/root/autodl-tmp/ablation'
ablation = "trace"

for idx, scene in enumerate(scenes):
    if prior[idx]:
        cmd = f'python train_glossysurfels.py -s {data_base_path}/{scene}_blender -m {data_save_path}/{scene}/{ablation} --eval -w --lambda_mask_entropy 0.05 --load_prior'
        print(cmd)
        os.system(cmd)
    else:
        cmd = f'python train_glossysurfels.py -s {data_base_path}/{scene}_blender -m {data_save_path}/{scene}/{ablation} --eval -w --lambda_mask_entropy 0.05'
        print(cmd)
        os.system(cmd)