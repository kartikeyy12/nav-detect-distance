import argparse
from pathlib import Path

from ultralytics import YOLO

PROJECT_DIR = Path.home() / "data" / "runs"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(Path.home() / "data" / "weights" / "yolo26n.pt"))
    parser.add_argument("--data", default=str(Path.home() / "data" / "navdet" / "data.yaml"))
    parser.add_argument("--name", default="n")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.resume:
        YOLO(PROJECT_DIR / args.name / "weights" / "last.pt").train(resume=True)
        return
    YOLO(args.weights).train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fraction=args.fraction,
        seed=0,
        amp=True,
        workers=args.workers,
        cache=False,
        patience=20,
        project=str(PROJECT_DIR),
        name=args.name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
