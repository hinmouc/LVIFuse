# -*-coding:utf-8 -*-

# File       : test.py
# Author     : hingmauc
# Time       : 2024/12/20 15:20
# Description:

import os
import warnings
warnings.filterwarnings("ignore")
from tqdm import tqdm

from utils.utils import *
from train import Model

#GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def calculate_dynamic_clip_limit(Y_channel):
    clip_limit_min = 1
    clip_limit_max = 16
    epsilon = 1e-8

    mu_Y = np.mean(Y_channel)
    sigma_Y = np.std(Y_channel)

    CV_norm = (sigma_Y / (mu_Y + sigma_Y + epsilon)) ** 0.5

    clip_limit = clip_limit_min + (clip_limit_max - clip_limit_min) * CV_norm
    clip_limit = np.clip(clip_limit, clip_limit_min, clip_limit_max)

    return clip_limit, 8


def apply_Clahe_equalization_clahe_Y(image_y):
    clip_limit, tile_grid_size = calculate_dynamic_clip_limit(image_y)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))
    enhanced_y = clahe.apply(np.uint8(image_y * 255)).astype(np.float32) / 255.0
    return enhanced_y


def eval(model, path_ir, path_vi, save_path):
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    with torch.no_grad():
        for imgname in tqdm(os.listdir(path_ir)):
            image_ir = image_read_cv2(os.path.join(path_ir, imgname), 'GRAY')[np.newaxis, np.newaxis, ...] / 255
            image_vis = image_read_cv2(os.path.join(path_vi, imgname), 'YCrCb')[:, :, 0] / 255
            image_vis_en = apply_Clahe_equalization_clahe_Y(image_vis)[np.newaxis, np.newaxis, ...]
            image_vis = image_vis[np.newaxis, np.newaxis, ...]

            ir = (torch.FloatTensor(image_ir)).to(device)
            vi = (torch.FloatTensor(image_vis)).to(device)
            vi_en = (torch.FloatTensor(image_vis_en)).to(device)

            data_Fuse, _ = model(vi, ir, vi_en)

            data_Fuse = (data_Fuse - torch.min(data_Fuse)) / (torch.max(data_Fuse) - torch.min(data_Fuse) + 1e-8)
            fused_image = np.squeeze((data_Fuse * 255).cpu().numpy())

            color_image = cv2.imread(os.path.join(path_vi, imgname))
            color_image_ycbcr = cv2.cvtColor(color_image, cv2.COLOR_BGR2YCrCb)
            color_image_ycbcr[:, :, 0] = fused_image
            final_image = cv2.cvtColor(color_image_ycbcr, cv2.COLOR_YCrCb2BGR)

            cv2.imwrite(os.path.join(save_path, imgname.split(sep='.')[0] + '.png'), final_image)


def main():
    path_ir = r"test_img\ir"
    path_vi = r"test_img\vi"
    path_save = r"test_result"

    check_path = r"checkpoint/checkpoint.pth"

    model = Model().to(device)
    checkpoint = torch.load(check_path, map_location=device)
    model.encoder_vi.load_state_dict(checkpoint['Encoder_VI'])
    model.encoder_ir.load_state_dict(checkpoint['Encoder_IR'])
    model.decoder.load_state_dict(checkpoint['Decoder'])
    model.wave_fusion.load_state_dict(checkpoint['WaveFuseLayer'])

    model.eval()

    eval(model, path_ir, path_vi, path_save)


if __name__ == '__main__':
    main()
