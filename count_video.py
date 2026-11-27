"""Detect soft drinks with a YOLO model and count them crossing a line.

Usage:
    python3 count_video.py --model weights/best.pt --source video.mp4
    python3 count_video.py --model weights/best.pt --source 0 --show

Needs: pip install ultralytics opencv-python
"""
import argparse

import cv2
from ultralytics import YOLO

from tracker import Detection, LineCounter


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="YOLO weights (.pt or .onnx)")
    p.add_argument("--source", required=True, help="video file, or camera index such as 0")
    p.add_argument("--conf", type=float, default=0.5, help="confidence threshold")
    p.add_argument("--line", type=float, default=0.5, help="line position, fraction of frame width")
    p.add_argument("--show", action="store_true", help="show the annotated video")
    args = p.parse_args()

    model = YOLO(args.model, task="detect")
    names = model.names
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")

    counter = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if counter is None:
            counter = LineCounter(line_x=w * args.line)

        result = model(frame, conf=args.conf, verbose=False)[0]
        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            name = names[int(box.cls[0])]
            detections.append(Detection(name, (x1 + x2) / 2, (y1 + y2) / 2))
            if args.show:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{name} {float(box.conf[0]):.2f}", (x1, max(15, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        for _, name, delta in counter.update(detections):
            print(f"{'+1 taken' if delta > 0 else '-1 returned'}: {name}")

        if args.show:
            x = int(counter.line_x)
            cv2.line(frame, (x, 0), (x, h), (0, 0, 255), 2)
            cv2.putText(frame, f"net: {counter.net()}", (10, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("smart fridge counter", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Net items removed:", counter.net() if counter else {})


if __name__ == "__main__":
    main()
