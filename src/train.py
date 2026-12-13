"""Huấn luyện CNN nhận diện biểu cảm trên FER+ / FER-2013 bằng Adam.

Chạy:
    python train.py                          # seed 42, lưu vào ../outputs
    python train.py 1 ../outputs_seed1       # seed 1, lưu vào thư mục riêng (để so sánh / ensemble)
Cần có augment.py cùng thư mục (tăng cường dữ liệu: lật, xoay, dịch, phóng/thu).
"""
import json
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from augment import augment
from data import CLASSES, get_loaders
from model import EmotionCNN

# ---------------- Cấu hình ----------------
DATA_PATH = "../data/raw/fer2013"   # thư mục chứa train/ và test/ (hoặc file .csv)
OUT_DIR = Path("../outputs")        # nơi lưu model tốt nhất và đồ thị (có thể đổi bằng tham số dòng lệnh)
EPOCHS = 60
BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4                 # phạt trọng số lớn (L2) để giảm overfit
LABEL_SMOOTHING = 0.1               # làm mượt nhãn để mô hình bớt "quá tự tin"
STEP_SIZE, GAMMA = 10, 0.5           # cứ STEP_SIZE epoch, learning rate nhân với GAMMA
SELECT_BY = "val_acc"               # chọn mô hình tốt nhất theo "val_acc" hoặc "val_loss"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, criterion, device):
    """Tính loss và độ chính xác trung bình trên một tập dữ liệu (không cập nhật trọng số)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += criterion(out, y).item() * len(y)
            correct += (out.argmax(dim=1) == y).sum().item()
            total += len(y)
    return total_loss / total, correct / total


def plot_history(history, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history["train_loss"], label="train")
    ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title("Loss")
    ax[1].plot(history["train_acc"], label="train")
    ax[1].plot(history["val_acc"], label="val")
    ax[1].set_title("Accuracy")
    for a in ax:
        a.set_xlabel("epoch")
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    global OUT_DIR
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    if len(sys.argv) > 2:
        OUT_DIR = Path(sys.argv[2])
    set_seed(seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = get_loaders(DATA_PATH, BATCH_SIZE)
    model = EmotionCNN().to(device)
    dropouts = [m.p for m in model.modules() if isinstance(m, nn.Dropout)]  # đọc Dropout thật sự trong model.py
    print(f"Thiết bị: {device} | seed {seed} | Dropout trong model: {dropouts} | lưu vào {OUT_DIR}")

    # Trọng số lớp: lớp càng ít ảnh (như disgust) càng được phạt nặng khi đoán sai
    train_labels = loaders["train"].dataset.tensors[1]
    counts = torch.bincount(train_labels, minlength=len(CLASSES)).float().clamp(min=1)
    print("Số ảnh train mỗi lớp:", dict(zip(CLASSES, counts.int().tolist())))
    class_weights = (counts.sum() / counts) ** 0.5       # căn bậc hai để không quá cực đoan
    class_weights = class_weights / class_weights.mean()  # chuẩn hóa để trung bình = 1

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=STEP_SIZE, gamma=GAMMA)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_score, best_epoch, best_val_acc = -float("inf"), 0, 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            x = augment(x)              # tăng cường dữ liệu: lật, xoay, dịch, phóng/thu ngẫu nhiên

            out = model(x)              # 1. Lan truyền thuận: ảnh -> dự đoán
            loss = criterion(out, y)    # 2. Tính loss (cross-entropy) giữa dự đoán và nhãn thật
            optimizer.zero_grad()       # 3. Xóa gradient của lần trước
            loss.backward()             # 4. Lan truyền ngược: tính gradient dLoss/dW cho mọi trọng số
            optimizer.step()            # 5. Adam dùng gradient để cập nhật trọng số

            total_loss += loss.item() * len(y)
            correct += (out.argmax(dim=1) == y).sum().item()
            total += len(y)

        train_loss, train_acc = total_loss / total, correct / total
        val_loss, val_acc = evaluate(model, loaders["val"], criterion, device)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()                # cập nhật learning rate theo lịch

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        note = ""
        score = val_acc if SELECT_BY == "val_acc" else -val_loss
        if score > best_score:  # lưu lại mô hình tốt nhất trên tập validation
            best_score, best_epoch, best_val_acc = score, epoch, val_acc
            torch.save(model.state_dict(), OUT_DIR / "best_model.pt")
            note = "  <- tốt nhất"
        print(f"Epoch {epoch:2d}/{EPOCHS} | lr {lr:.1e} | train loss {train_loss:.3f} acc {train_acc:.3f} "
              f"| val loss {val_loss:.3f} acc {val_acc:.3f}{note}")

    # Đánh giá lần cuối trên tập test bằng mô hình tốt nhất
    model.load_state_dict(torch.load(OUT_DIR / "best_model.pt", map_location=device))
    _, test_acc = evaluate(model, loaders["test"], criterion, device)
    print(f"\nĐộ chính xác trên tập test: {test_acc:.3f}")

    # Ghi lại cấu hình và kết quả để lập bảng so sánh sau này
    results = {
        "seed": seed, "dropout": dropouts, "epochs": EPOCHS, "lr": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY, "label_smoothing": LABEL_SMOOTHING,
        "step_size": STEP_SIZE, "gamma": GAMMA, "select_by": SELECT_BY,
        "best_epoch": best_epoch, "best_val_acc": round(best_val_acc, 4), "test_acc": round(test_acc, 4),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
    plot_history(history, OUT_DIR / "training_curves.png")
    print("Đã lưu best_model.pt, training_curves.png và results.json trong", OUT_DIR)


if __name__ == "__main__":
    main()
