"""Nạp dữ liệu FER-2013 thành các tensor PyTorch (ảnh xám 48x48, giá trị 0..1).

Hỗ trợ 2 dạng dữ liệu hay gặp trên Kaggle:
  1) fer2013.csv        : Training -> train, PublicTest -> val, PrivateTest -> test
  2) thư mục ảnh        : <thư_mục>/train/<lớp>/*.png  và  <thư_mục>/test/<lớp>/*.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

# 7 biểu cảm, đúng thứ tự nhãn 0..6 của file fer2013.csv
CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def load_from_csv(csv_path):
    df = pd.read_csv(csv_path)
    # mỗi ô "pixels" là chuỗi 2304 số cách nhau bởi dấu cách -> mảng 48x48
    images = np.stack([np.array(p.split(), dtype=np.uint8) for p in df["pixels"]])
    images = images.reshape(-1, 48, 48)
    labels = df["emotion"].to_numpy()
    usage = df["Usage"].to_numpy()

    data = {}
    for name, usage_name in [("train", "Training"), ("val", "PublicTest"), ("test", "PrivateTest")]:
        mask = usage == usage_name
        data[name] = (images[mask], labels[mask])
    return data


def load_from_folder(root):
    def read_split(split):
        images, labels = [], []
        for label, class_name in enumerate(CLASSES):
            folder = Path(root) / split / class_name
            if not folder.is_dir():
                raise FileNotFoundError(f"Không thấy thư mục: {folder}")
            for file in sorted(folder.glob("*.*")):
                img = Image.open(file).convert("L").resize((48, 48))
                images.append(np.array(img, dtype=np.uint8))
                labels.append(label)
        return np.stack(images), np.array(labels)

    x, y = read_split("train")
    x_test, y_test = read_split("test")

    # tách ngẫu nhiên 10% ảnh train làm tập validation
    idx = np.random.default_rng(42).permutation(len(x))
    n_val = len(x) // 10
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return {
        "train": (x[train_idx], y[train_idx]),
        "val": (x[val_idx], y[val_idx]),
        "test": (x_test, y_test),
    }


def get_loaders(data_path, batch_size=64):
    """Trả về dict {'train': ..., 'val': ..., 'test': ...} các DataLoader."""
    path = Path(data_path)
    data = load_from_csv(path) if path.suffix == ".csv" else load_from_folder(path)

    loaders = {}
    for name, (images, labels) in data.items():
        x = torch.from_numpy(images).float().unsqueeze(1) / 255.0  # (N, 1, 48, 48), 0..1
        y = torch.from_numpy(labels).long()
        loaders[name] = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=(name == "train"))
    return loaders


if __name__ == "__main__":
    # chạy thử: python data.py  -> in số ảnh của từng tập
    loaders = get_loaders("../data/raw/fer2013")
    for name, loader in loaders.items():
        print(name, len(loader.dataset), "ảnh")
