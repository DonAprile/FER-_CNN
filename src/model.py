"""CNN nhận diện biểu cảm: ảnh xám 48x48 -> 7 lớp. Khớp với sơ đồ CNN.

Ảnh 1x48x48
  -> Khối 1: Conv(32) -> BN -> ReLU -> MaxPool   -> 32x24x24
  -> Khối 2: Conv(64) -> BN -> ReLU -> MaxPool   -> 64x12x12
  -> Khối 3: Conv(128) -> BN -> ReLU -> MaxPool  -> 128x6x6
  -> Flatten (4608) -> Linear(256) -> ReLU -> Dropout(0.5) -> Linear(7)
"""

import torch
import torch.nn as nn


class EmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()

        # Phần trích xuất đặc trưng (các khối tích chập)
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 48 -> 24

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 24 -> 12

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 12 -> 6
        )

        # Phần phân loại (kết nối đầy đủ)
        self.classifier = nn.Sequential(
            nn.Flatten(),                  # 128 * 6 * 6 = 4608
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(),
            nn.Dropout(0.5),               # tắt ngẫu nhiên 50% neuron để giảm overfitting
            nn.Linear(256, num_classes),   # 7 đầu ra (chưa qua softmax)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


if __name__ == "__main__":
    # chạy thử: python model.py
    model = EmotionCNN()
    out = model(torch.randn(4, 1, 48, 48))
    n_params = sum(p.numel() for p in model.parameters())
    print("đầu ra:", tuple(out.shape), "| số tham số:", f"{n_params:,}")



