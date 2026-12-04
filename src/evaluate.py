"""Đánh giá mô hình tốt nhất trên tập test: độ chính xác từng lớp + ma trận nhầm lẫn.

Chạy:  python evaluate.py   (sau khi đã chạy train.py)
"""
import matplotlib.pyplot as plt
import numpy as np
import torch

from sklearn.metrics import classification_report

from data import CLASSES, get_loaders
from model import EmotionCNN
from train import DATA_PATH, OUT_DIR  # dùng chung cấu hình với train.py


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EmotionCNN().to(device)
    model.load_state_dict(torch.load(OUT_DIR / "best_model.pt", map_location=device))
    model.eval()

    test_loader = get_loaders(DATA_PATH)["test"]

    # Ma trận nhầm lẫn: cm[nhãn thật][nhãn dự đoán] = số ảnh
    n = len(CLASSES)
    cm = np.zeros((n, n), dtype=int)
    y_true = []
    y_pred = []
    with torch.no_grad():
        for x, y in test_loader:
            pred = model(x.to(device)).argmax(dim=1).cpu()

            y_true.extend(y.tolist())
            y_pred.extend(pred.tolist())

            for true_label, pred_label in zip(y.tolist(), pred.tolist()):
                cm[true_label][pred_label] += 1
    # In báo cáo phân loại
    print(classification_report(
    y_true,
    y_pred,
    labels=list(range(len(CLASSES))),
    target_names=CLASSES,
    digits=4,
    zero_division=0
    ))

    print(f"Độ chính xác tổng thể: {cm.trace() / cm.sum():.3f}\n")
    for i, name in enumerate(CLASSES):
        print(f"{name:9s} đúng {cm[i][i] / cm[i].sum():.1%}  ({cm[i].sum()} ảnh)")

    # Vẽ ma trận nhầm lẫn (mỗi hàng chia cho tổng hàng -> tỉ lệ)
    ratio = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(ratio, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title("Ma trận nhầm lẫn (tỉ lệ theo hàng)")
    for i in range(n):
        for j in range(n):
            color = "white" if ratio[i][j] > 0.5 else "black"
            ax.text(j, i, f"{ratio[i][j]:.2f}", ha="center", va="center", color=color, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)
    print("\nĐã lưu confusion_matrix.png trong", OUT_DIR)


if __name__ == "__main__":
    main()
