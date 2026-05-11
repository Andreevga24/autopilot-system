#!/usr/bin/env python3
"""
Прогон детектора по видео с отображением результата в окне (OpenCV imshow).

Пример:
  py -3 src\\preview_video.py --video test\\1.mp4
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preview YOLO detections on a video with a live window.")
    p.add_argument("--video", type=Path, required=True, help="Путь к видео (например: test/1.mp4)")
    p.add_argument(
        "--weights",
        type=Path,
        default=Path("runs/detect/runs/yolo26n_labelme_25e/weights/best.pt"),
        help="Путь к весам модели (по умолчанию: best.pt после обучения)",
    )
    p.add_argument("--conf", type=float, default=0.25, help="Порог уверенности (по умолчанию: 0.25)")
    p.add_argument("--imgsz", type=int, default=640, help="Размер стороны входа (по умолчанию: 640)")
    p.add_argument("--device", type=str, default="cpu", help="Устройство (cpu или 0,1.. для GPU)")
    p.add_argument("--stride", type=int, default=1, help="Показывать каждый N-й кадр (по умолчанию: 1)")
    p.add_argument(
        "--save-only",
        action="store_true",
        help="Не показывать окно, только сохранить видео с боксами (fallback если GUI недоступен).",
    )
    p.add_argument("--project", type=Path, default=Path("runs"), help="Куда сохранять результат (по умолчанию: runs)")
    p.add_argument("--name", type=str, default="predict_preview", help="Имя запуска (папка внутри project)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not args.video.is_file():
        raise SystemExit(f"Видео не найдено: {args.video}")
    if not args.weights.is_file():
        raise SystemExit(f"Веса не найдены: {args.weights}")
    if args.stride < 1:
        raise SystemExit("--stride должен быть >= 1")

    model = YOLO(str(args.weights))

    if args.save_only:
        model.predict(
            source=str(args.video),
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            stream=False,
            save=True,
            project=str(args.project),
            name=args.name,
        )
        print(f"Сохранено в: {args.project / 'detect' / args.name}")
        return 0

    win = "YOLO preview (press Q to quit)"
    try:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    except cv2.error:
        # GUI недоступен в текущей сборке/среде — сохраняем в файл вместо показа
        model.predict(
            source=str(args.video),
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            stream=False,
            save=True,
            project=str(args.project),
            name=args.name,
        )
        print(f"GUI недоступен, сохранено в: {args.project / 'detect' / args.name}")
        return 0

    t0 = time.time()
    shown = 0

    for i, r in enumerate(
        model.predict(
            source=str(args.video),
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            stream=True,
            verbose=False,
        )
    ):
        if i % args.stride != 0:
            continue

        frame = r.plot()  # numpy array (BGR)
        cv2.imshow(win, frame)
        shown += 1

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break

    dt = max(1e-6, time.time() - t0)
    fps = shown / dt
    print(f"Показано кадров: {shown}, скорость отображения ~ {fps:.2f} FPS")

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

