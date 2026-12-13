"""Nhận diện biểu cảm khuôn mặt theo thời gian thực bằng webcam (có làm mượt dự đoán).

Chạy:  python webcam.py   (sau khi đã chạy train.py). Nhấn 'q' để thoát.
"""
from collections import deque

import cv2
import numpy as np
import torch

from data import CLASSES
from model import EmotionCNN

WEIGHTS = "../outputs/best_model.pt"
SMOOTH_FRAMES = 10  # lấy trung bình xác suất của 10 khung hình gần nhất

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EmotionCNN().to(device)
model.load_state_dict(torch.load(WEIGHTS, map_location=device))
model.eval()

face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
history = deque(maxlen=SMOOTH_FRAMES)  # xác suất 7 lớp của các khung hình gần nhất


def predict_probs(gray_face):
    """Ảnh xám của một khuôn mặt -> vector 7 xác suất."""
    face = cv2.resize(gray_face, (48, 48))
    x = torch.from_numpy(face).float().div(255).reshape(1, 1, 48, 48).to(device)
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)[0].cpu().numpy()


def draw_bars(frame, probs):
    """Vẽ thanh xác suất của 7 biểu cảm ở góc trái màn hình."""
    for i, (name, p) in enumerate(zip(CLASSES, probs)):
        y = 20 + i * 22
        cv2.rectangle(frame, (95, y - 10), (95 + int(p * 120), y + 4), (0, 200, 0), -1)
        cv2.putText(frame, name, (5, y + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Không mở được webcam")
        return

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        if len(faces) > 0:
            # chỉ xử lý khuôn mặt lớn nhất (người đứng gần webcam nhất)
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            history.append(predict_probs(gray[y:y + h, x:x + w]))
            avg = np.mean(history, axis=0)  # làm mượt: trung bình các khung hình gần nhất
            k = int(avg.argmax())

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{CLASSES[k]} {avg[k]:.0%}", (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            draw_bars(frame, avg)
        else:
            history.clear()  # mất khuôn mặt thì xóa lịch sử

        cv2.imshow("Nhan dien bieu cam - nhan q de thoat", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
