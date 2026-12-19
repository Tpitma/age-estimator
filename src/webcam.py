"""Live age estimation from your webcam.

    python src/webcam.py                      # default camera
    python src/webcam.py --camera 1           # another camera
    python src/webcam.py --image me.jpg       # run on a photo instead

Keys while running:  q = quit,  s = save a screenshot
Nothing is recorded or uploaded; frames only live in memory.
"""

import argparse
import time
from pathlib import Path

import cv2
import torch
from PIL import Image

from dataset import eval_transform
from model import get_device, load_checkpoint, predict_with_flip


class FaceDetector:
    """OpenCV's Haar cascade: ships with opencv-python, so there's nothing to download."""

    def __init__(self):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError("Face cascade not found. OpenCV 5 no longer bundles it - run: "
                               "pip install 'opencv-python>=4.8,<5'")

    def __call__(self, frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6,
                                              minSize=(80, 80))
        return [tuple(int(v) for v in f) for f in faces]


def expand_box(box, frame_shape, margin=0.4):
    """Haar boxes are tight around the face; UTKFace crops include hair and chin,
    so widen the box to match what the model saw during training."""
    x, y, w, h = box
    H, W = frame_shape[:2]
    cx, cy = x + w / 2, y + h / 2
    size = max(w, h) * (1 + margin)
    x1, y1 = int(max(0, cx - size / 2)), int(max(0, cy - size / 2))
    x2, y2 = int(min(W, cx + size / 2)), int(min(H, cy + size / 2))
    return x1, y1, x2, y2


class AgeSmoother:
    """Per-frame predictions jitter. Match each face to the nearest face from
    recent frames and keep an exponential moving average of its age."""

    def __init__(self, alpha=0.15, max_missing=15):
        self.alpha, self.max_missing = alpha, max_missing
        self.tracks, self.next_id = {}, 0

    def update(self, boxes, ages):
        smoothed, used = [], set()
        for (x, y, w, h), age in zip(boxes, ages):
            cx, cy = x + w / 2, y + h / 2
            best, best_d = None, w * 0.6
            for tid, t in self.tracks.items():
                d = ((t["cx"] - cx) ** 2 + (t["cy"] - cy) ** 2) ** 0.5
                if tid not in used and d < best_d:
                    best, best_d = tid, d
            if best is None:
                best = self.next_id
                self.next_id += 1
                self.tracks[best] = {"age": age}
            t = self.tracks[best]
            t.update(cx=cx, cy=cy, missing=0, age=(1 - self.alpha) * t["age"] + self.alpha * age)
            used.add(best)
            smoothed.append(t["age"])
        for tid in list(self.tracks):
            if tid not in used:
                self.tracks[tid]["missing"] += 1
                if self.tracks[tid]["missing"] > self.max_missing:
                    del self.tracks[tid]
        return smoothed


class AgeEstimator:
    def __init__(self, checkpoint):
        self.device = get_device()
        self.model, ckpt = load_checkpoint(checkpoint, self.device)
        self.transform = eval_transform(ckpt["img_size"])
        self.detector = FaceDetector()
        print(f"Loaded {ckpt['arch']} (val MAE {ckpt.get('val_mae', float('nan')):.2f} years) "
              f"on {self.device}")

    @torch.no_grad()
    def predict(self, frame_bgr):
        """Returns a list of (face_box, age) for every face in the frame."""
        boxes = self.detector(frame_bgr)
        if not boxes:
            return []
        crops = []
        for box in boxes:
            x1, y1, x2, y2 = expand_box(box, frame_bgr.shape)
            rgb = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            crops.append(self.transform(Image.fromarray(rgb)))
        batch = torch.stack(crops).to(self.device)
        ages = predict_with_flip(self.model, batch).clamp(1, 100).cpu().tolist()
        return list(zip(boxes, ages))


def draw(frame, box, age):
    x, y, w, h = box
    colour = (80, 200, 120)
    cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2, cv2.LINE_AA)
    label = f"Age ~{age:.0f}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    top = max(y - th - 12, 0)
    cv2.rectangle(frame, (x, top), (x + tw + 12, top + th + 12), colour, -1)
    cv2.putText(frame, label, (x + 6, top + th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (20, 20, 20), 2, cv2.LINE_AA)


def run_image(estimator, path):
    frame = cv2.imread(path)
    if frame is None:
        raise FileNotFoundError(path)
    results = estimator.predict(frame)
    for box, age in results:
        draw(frame, box, age)
        print(f"Face at {box}: ~{age:.1f} years")
    if not results:
        print("No face found.")
    out = Path(path).with_name(Path(path).stem + "_age.jpg")
    cv2.imwrite(str(out), frame)
    print(f"Saved {out}")


def run_webcam(estimator, camera):
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"Couldn't open camera {camera}. On macOS, allow camera access "
                           "for your terminal in System Settings > Privacy & Security > Camera.")
    smoother, fps, last = AgeSmoother(), 0.0, time.time()
    print("Press q to quit, s to save a screenshot.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror view feels natural
        results = estimator.predict(frame)
        boxes = [b for b, _ in results]
        ages = smoother.update(boxes, [a for _, a in results])
        for box, age in zip(boxes, ages):
            draw(frame, box, age)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1 / max(now - last, 1e-6))
        last = now
        cv2.putText(frame, f"{fps:.0f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("Age estimator (q to quit)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            name = f"screenshot_{int(now)}.jpg"
            cv2.imwrite(name, frame)
            print(f"Saved {name}")
    cap.release()
    cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--image", help="estimate ages in a photo instead of the webcam")
    args = p.parse_args()

    estimator = AgeEstimator(args.checkpoint)
    if args.image:
        run_image(estimator, args.image)
    else:
        run_webcam(estimator, args.camera)


if __name__ == "__main__":
    main()
