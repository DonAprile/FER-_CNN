"""Grad-CAM: xem mô hình "nhìn" vào vùng nào của khuôn mặt khi dự đoán.

Chạy:  python gradcam.py   (sau khi đã chạy train.py) -> lưu ../outputs/gradcam.png
Ý tưởng: lấy các bản đồ đặc trưng của lớp tích chập cuối, nhân với độ quan trọng
(gradient trung bình) của từng kênh đối với lớp được dự đoán, cộng lại rồi ReLU.
"""
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import CLASSES, get_loaders
from model import EmotionCNN
from train import DATA_PATH, OUT_DIR  # dùng chung cấu hình với train.py

SAMPLES_PER_CLASS = 2


def grad_cam(model, x, class_idx=None):
    """x: (1, 1, 48, 48). Trả về (bản đồ nhiệt 48x48 trong 0..1, lớp dự đoán, xác suất)."""
    feats, grads = [], []
    target = [m for m in model.features if isinstance(m, nn.ReLU)][-1]  # ReLU cuối của phần Conv

    def forward_hook(module, inputs, output):
        feats.append(output)
        output.register_hook(lambda g: grads.append(g))  # lấy gradient khi lan truyền ngược

    handle = target.register_forward_hook(forward_hook)
    out = model(x)
    probs = torch.softmax(out, dim=1)[0]
    k = int(probs.argmax()) if class_idx is None else class_idx
    model.zero_grad()
    out[0, k].backward()  # gradient của điểm số lớp k theo bản đồ đặc trưng
    handle.remove()

    weights = grads[0].mean(dim=(2, 3), keepdim=True)            # độ quan trọng của từng kênh
    cam = F.relu((weights * feats[0]).sum(dim=1, keepdim=True))  # tổng có trọng số + ReLU
    cam = F.interpolate(cam, size=(48, 48), mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy(), k, probs.detach().cpu().numpy()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EmotionCNN().to(device)
    model.load_state_dict(torch.load(OUT_DIR / "best_model.pt", map_location=device))
    model.eval()

    images, labels = get_loaders(DATA_PATH)["test"].dataset.tensors

    n_cols = SAMPLES_PER_CLASS * 2  # mỗi mẫu: ảnh gốc + ảnh chồng bản đồ nhiệt
    fig, axes = plt.subplots(len(CLASSES), n_cols, figsize=(2.2 * n_cols, 2.3 * len(CLASSES)))
    for row, class_name in enumerate(CLASSES):
        idxs = (labels == row).nonzero().flatten()[:SAMPLES_PER_CLASS]
        for j, idx in enumerate(idxs):
            x = images[idx].unsqueeze(0).to(device)
            cam, pred, probs = grad_cam(model, x)
            img = images[idx, 0].numpy()

            ax_img, ax_cam = axes[row][2 * j], axes[row][2 * j + 1]
            ax_img.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax_img.set_title(f"thật: {class_name}", fontsize=8)
            ax_cam.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax_cam.imshow(cam, cmap="jet", alpha=0.45)
            ax_cam.set_title(f"đoán: {CLASSES[pred]} {probs[pred]:.0%}", fontsize=8)
    for ax in axes.flatten():
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "gradcam.png", dpi=150)
    print("Đã lưu gradcam.png trong", OUT_DIR)


if __name__ == "__main__":
    main()
