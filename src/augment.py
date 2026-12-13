"""Tăng cường dữ liệu (data augmentation) trên GPU.

Mỗi ảnh trong batch được biến đổi ngẫu nhiên RIÊNG:
  lật ngang, xoay ±15 độ, dịch ±10%, phóng to/thu nhỏ 0.9 - 1.1 lần.

Dùng trong train.py (chỉ khi huấn luyện, không dùng khi validation/test):
    x = augment(x)      # x có dạng (N, 1, 48, 48), giá trị 0..1
"""
import math

import torch
import torch.nn.functional as F


def augment(x, max_angle=15, max_shift=0.1, scale_range=0.1):
    n, device = x.size(0), x.device

    # 1. Lật ngang ngẫu nhiên một nửa số ảnh
    flip = torch.rand(n, device=device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), torch.flip(x, dims=[3]), x)

    # 2. Chọn ngẫu nhiên góc xoay, độ dịch và tỉ lệ cho từng ảnh
    angle = (torch.rand(n, device=device) * 2 - 1) * math.radians(max_angle)
    shift = (torch.rand(n, 2, device=device) * 2 - 1) * (max_shift * 2)  # toạ độ chuẩn hoá [-1, 1]: 10% ảnh = 0.2
    scale = 1 + (torch.rand(n, device=device) * 2 - 1) * scale_range

    # 3. Ma trận biến đổi affine 2x3 cho từng ảnh (xoay + phóng to + dịch)
    cos = torch.cos(angle) / scale
    sin = torch.sin(angle) / scale
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = cos
    theta[:, 0, 1] = -sin
    theta[:, 1, 0] = sin
    theta[:, 1, 1] = cos
    theta[:, :, 2] = shift

    # 4. Áp dụng biến đổi; vùng trống ở mép được lấp bằng pixel biên của ảnh
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)
