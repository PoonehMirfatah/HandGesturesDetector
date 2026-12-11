"""Command-line entry points for the course project."""

import argparse
import os
from pathlib import Path

from .classes import CLASS_NAMES, SPLITS
from .dataset import check_dataset, extract_frames, init_recordings
from .training import MODEL_SIZES


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def parser():
    app = argparse.ArgumentParser(description="YOLO26 hand gesture detection")
    commands = app.add_subparsers(dest="command", required=True)
    commands.add_parser("classes", help="print the class IDs and recording folder names")
    init = commands.add_parser("init-recordings", help="create the recording folder structure")
    init.add_argument("--recordings", default="recordings")
    extract = commands.add_parser("extract", help="sample frames from recorded clips")
    extract.add_argument("--recordings", default="recordings")
    extract.add_argument("--sample-fps", type=float, default=2.0)
    extract.add_argument("--mirror-session", nargs="*", help="unmirror listed recording sessions")
    label = commands.add_parser("annotate", help="draw YOLO bounding boxes on extracted frames")
    label.add_argument("--split", choices=("all", *SPLITS), default="all")
    label.add_argument("--review", action="store_true", help="include already reviewed or excluded frames")
    label.add_argument("--clip", default="", help="filter by part of a class/session/clip path")
    check = commands.add_parser("check-data", help="check labels, split isolation, and class coverage")
    train = commands.add_parser("train", help="fine-tune one or more YOLO26 models")
    train.add_argument("--models", nargs="+", choices=MODEL_SIZES.keys(), default=["n", "s", "m"])
    train.add_argument("--epochs", type=positive_int, default=50)
    train.add_argument("--imgsz", type=positive_int, default=512)
    train.add_argument("--batch", type=positive_int, default=4)
    train.add_argument("--workers", type=int, default=0)
    train.add_argument("--seed", type=int, default=42)
    val = commands.add_parser("evaluate", help="compare completed models and select on validation mAP")
    export = commands.add_parser("export", help="export the selected checkpoint to ONNX")
    demo = commands.add_parser("demo", help="display predictions on webcam or a video file")
    demo.add_argument("--source", default="0")
    demo.add_argument("--weights", help="use a specific .pt or .onnx; default is the exported model")
    demo.add_argument("--imgsz", type=positive_int)
    demo.add_argument("--conf", type=float, default=0.25)
    demo.add_argument("--save", help="save the annotated frames to a new .mp4")
    demo.add_argument("--headless", action="store_true", help="process without opening a window")
    for command in (extract, label, check, train, val, export):
        command.add_argument("--data", default="dataset")
    for command in (train, val, export, demo):
        command.add_argument("--run", default="runs/gestures")
    for command in (train, val, demo):
        command.add_argument("--device", default="auto", help="auto, cpu, or CUDA device index such as 0")
    return app


def main():
    app = parser()
    args = app.parse_args()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("runs/.ultralytics").resolve()))
    data = Path(getattr(args, "data", "dataset")).resolve()
    run = Path(getattr(args, "run", "runs/gestures")).resolve()
    try:
        if args.command == "classes":
            for index, name in enumerate(CLASS_NAMES):
                print(f"{index:2} {name}")
            print(" - background (no target boxes)")
        elif args.command == "init-recordings":
            init_recordings(Path(args.recordings).resolve())
        elif args.command == "extract":
            if not 0 < args.sample_fps <= 60:
                raise ValueError("--sample-fps must be greater than 0 and at most 60.")
            extract_frames(Path(args.recordings).resolve(), data, args.sample_fps, args.mirror_session)
        elif args.command == "annotate":
            from .annotate import annotate

            annotate(data, args.split, args.review, args.clip)
        elif args.command == "check-data":
            yaml, _, summary = check_dataset(data)
            for split, counts in summary.items():
                print(f"{split}: {counts['images']} images, {counts['instances']} objects, "
                      f"{counts['negative_images']} negatives, {counts['clips']} clips")
            print(f"Ready for training: {yaml}")
        elif args.command == "train":
            from .training import train

            if args.imgsz < 32 or args.imgsz % 32 or args.workers < 0:
                raise ValueError("Use an image size divisible by 32 and a nonnegative worker count.")
            train(args, run, data)
        elif args.command == "evaluate":
            from .evaluation import evaluate

            evaluate(args, run, data)
        elif args.command == "export":
            from .demo import export_onnx

            export_onnx(run, data)
        elif args.command == "demo":
            from .demo import demo

            if not 0 < args.conf <= 1:
                raise ValueError("--conf must be greater than 0 and at most 1.")
            demo(args, run)
    except (ValueError, OSError) as error:
        app.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
