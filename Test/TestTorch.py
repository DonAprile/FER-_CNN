"""Demo nhận diện biểu cảm: trên 1 ảnh hoặc qua webcam (phát hiện mặt bằng Haar cascade).

Ví dụ:
    python predict.py --weights runs/exp1/best.pt --image mat.jpg --out ketqua.jpg
    python predict.py --weights runs/exp1/best.pt --webcam      # nhấn 'q' để thoát
"""
import argparse

import cv2
import torch

from data import IMG_SIZE, MEAN, STD
from model import EmotionCNN


def load_model(path, device):
    ckpt = torch.load(path, map_location=device)
    model = EmotionCNN(len(ckpt["classes"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["classes"]


@torch.no_grad()
def predict_face(model, gray_face, device):
    """gray_face: ảnh xám uint8 bất kỳ kích thước -> vector xác suất 7 lớp."""
    face = cv2.resize(gray_face, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(face).float().div(255).sub(MEAN).div(STD)[None, None].to(device)
    return torch.softmax(model(x), dim=1)[0].cpu().numpy()


def annotate(frame, detector, model, classes, device):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
    # Không thấy mặt (vd. ảnh đã crop sẵn kiểu FER-2013) -> coi cả ảnh là 1 khuôn mặt
    if len(faces) == 0:
        h, w = gray.shape
        faces = [(0, 0, w, h)]
    for (x, y, w, h) in faces:
        probs = predict_face(model, gray[y : y + h, x : x + w], device)
        k = int(probs.argmax())
        label = f"{classes[k]} {probs[k] * 100:.0f}%"
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
        cv2.putText(frame, label, (x, max(y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", help="đường dẫn ảnh cần dự đoán")
    ap.add_argument("--out", default="pred.jpg", help="nơi lưu ảnh kết quả (chế độ --image)")
    ap.add_argument("--webcam", action="store_true")
    ap.add_argument("--camera-id", type=int, default=0)
    args = ap.parse_args()
    if not args.image and not args.webcam:
        ap.error("Cần --image <file> hoặc --webcam")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_model(args.weights, device)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(args.image)
        cv2.imwrite(args.out, annotate(frame, detector, model, classes, device))
        print(f"Đã lưu kết quả: {args.out}")
        return

    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        raise RuntimeError("Không mở được webcam")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("FER-2013 - nhan 'q' de thoat", annotate(frame, detector, model, classes, device))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
