"""Nhận diện biểu cảm khuôn mặt theo thời gian thực bằng webcam.

Chạy:  python webcam.py   (sau khi đã chạy train.py). Nhấn 'q' để thoát.
"""

import cv2
import torch

from data import CLASSES
from model import EmotionCNN

WEIGHTS = "../outputs/best_model.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EmotionCNN().to(device)
model.load_state_dict(torch.load(WEIGHTS, map_location=device))
model.eval()

# Bộ phát hiện khuôn mặt có sẵn của OpenCV (Haar cascade)
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def predict_emotion(gray_face):
    """Nhận ảnh xám của một khuôn mặt, trả về (tên biểu cảm, xác suất)."""
    face = cv2.resize(gray_face, (48, 48))
    x = torch.from_numpy(face).float().div(255).reshape(1, 1, 48, 48).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]  # đổi 7 đầu ra thành xác suất
    k = int(probs.argmax())
    return CLASSES[k], float(probs[k])


def main():
    cap = cv2.VideoCapture(0)  # 0 = webcam mặc định
    if not cap.isOpened():
        print("Không mở được webcam")
        return

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            emotion, prob = predict_emotion(gray[y:y + h, x:x + w])
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{emotion} {prob:.0%}", (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("Nhan dien bieu cam - nhan q de thoat", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

