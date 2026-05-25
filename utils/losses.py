# -*-coding:utf-8 -*-

# File       : losses.py
# Author     : hingmauc
# Time       : 2024/10/23 14:29
# Description：

import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ContrastLoss(nn.Module):
    def __init__(self, filter_type='sobel'):
        super(ContrastLoss, self).__init__()
        if filter_type == 'sobel':
            self.kernel_x = torch.tensor([[-1, 0, 1],
                                          [-2, 0, 2],
                                          [-1, 0, 1]], dtype=torch.float32, requires_grad=False).unsqueeze(0).unsqueeze(0)
            self.kernel_y = torch.tensor([[-1, -2, -1],
                                          [0, 0, 0],
                                          [1, 2, 1]], dtype=torch.float32, requires_grad=False).unsqueeze(0).unsqueeze(0)

    def high_pass_filter(self, image, kernel):
        if image.is_cuda:
            kernel = kernel.to(image.device)
        else:
            kernel = kernel

        channels = image.shape[1]
        kernel = kernel.repeat(channels, 1, 1, 1)

        filtered = F.conv2d(image, kernel, padding=1, groups=channels)
        return filtered

    def forward(self, original_image, enhanced_image):
        original_filtered_x = self.high_pass_filter(original_image, self.kernel_x)
        original_filtered_y = self.high_pass_filter(original_image, self.kernel_y)

        enhanced_filtered_x = self.high_pass_filter(enhanced_image, self.kernel_x)
        enhanced_filtered_y = self.high_pass_filter(enhanced_image, self.kernel_y)

        original_contrast = original_filtered_x.std(dim=[2, 3]) + original_filtered_y.std(dim=[2, 3])
        enhanced_contrast = enhanced_filtered_x.std(dim=[2, 3]) + enhanced_filtered_y.std(dim=[2, 3])

        loss = F.l1_loss(original_contrast, enhanced_contrast)
        return loss


class Losses1(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.ssim = kornia.losses.SSIMLoss(11, reduction='mean')

    def gradient(self, x):
        return kornia.filters.SpatialGradient()(x)

    def forward(self, vi, ir, vi_hat, ir_hat):
        total_loss = 1 * self.mse(vi,vi_hat) + 5 * self.ssim(vi,vi_hat)+\
                     1 * self.mse(ir,ir_hat) + 5 * self.ssim(ir,ir_hat)

        print("Total Loss:", total_loss.item())
        return total_loss


class Losses2(nn.Module):
    def __init__(self):
        super().__init__()
        self.contrast_loss = ContrastLoss().to(device)

    def gradient(self, input):
        kernel_x = torch.FloatTensor([[0, 0], [-1, 1]]).view(1, 1, 2, 2).to(device)
        kernel_y = kernel_x.transpose(2, 3)
        gradient_x = torch.abs(F.conv2d(input, kernel_x, stride=1, padding=1))
        gradient_y = torch.abs(F.conv2d(input, kernel_y, stride=1, padding=1))
        gradient_x = (gradient_x - torch.min(gradient_x)) / (torch.max(gradient_x) - torch.min(gradient_x) + 0.0001)
        gradient_y = (gradient_y - torch.min(gradient_y)) / (torch.max(gradient_y) - torch.min(gradient_y) + 0.0001)

        return gradient_x + gradient_y

    def angle(self, a, b):
        vector = a * b
        up = torch.sum(vector)
        down = torch.sqrt(torch.sum(a ** 2)) * torch.sqrt(torch.sum(b ** 2))
        down += 1e-8
        theta = torch.acos(up / down)
        return theta

    def forward(self, Y_f, vi, ir, vi_y_en):
        total_loss = 20 * F.l1_loss(self.gradient(Y_f) , torch.max(self.gradient(ir), self.gradient(vi)))+\
                     0.45 * torch.mean(self.angle(Y_f,vi))+\
                     1 * self.contrast_loss(Y_f, vi_y_en)

        print("Total Loss:", total_loss.item())
        return total_loss
