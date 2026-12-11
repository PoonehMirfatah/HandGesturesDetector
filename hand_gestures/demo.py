"""Export the validation-selected checkpoint and run a frame-by-frame demo."""

import json
import shutil
import time
from pathlib import Path

from .dataset import digest, write_text
from .training import get_device, read_experiment


def export_onnx(root, data_root):
    from ultralytics import YOLO

    read_experiment(root, data_root)
    selection_path = root / "report" / "selection.json"
    if not selection_path.is_file():
        raise ValueError("Run evaluate to select a checkpoint before export.")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    name = selection["model"]
    checkpoint = root / "train" / name / "weights" / "best.pt"
    if not checkpoint.is_file() or digest(checkpoint) != selection["checkpoint_sha256"]:
        raise ValueError("Selected weights changed after evaluation. Run evaluate again.")

    destination = root / "deploy"
    destination.mkdir(parents=True, exist_ok=True)
    staging = destination / f"{name}-export.pt"
    shutil.copyfile(checkpoint, staging)
    try:
        model = YOLO(str(staging))
        onnx = Path(model.export(format="onnx", imgsz=selection["imgsz"], device="cpu",
                                batch=1, simplify=False, opset=17))
        example_path = (data_root / "val.txt").read_text(encoding="utf-8").splitlines()[0]
        example = str(data_root / example_path)
        result = YOLO(str(onnx), task="detect").predict(example, device="cpu", imgsz=selection["imgsz"], verbose=False)[0]
        if result.boxes is None or result.names != model.names:
            raise ValueError("Exported ONNX did not preserve the detector and class metadata.")
        output = destination / f"{name}.onnx"
        onnx.replace(output)
        write_text(destination / "deployment.json", json.dumps({
            "model": name, "file": output.name, "imgsz": selection["imgsz"],
            "checkpoint_sha256": selection["checkpoint_sha256"],
            "verified_backend": "ONNX Runtime CPU",
        }, indent=2) + "\n")
    finally:
        staging.unlink(missing_ok=True)
        staging.with_suffix(".onnx").unlink(missing_ok=True)
    print(f"Exported and verified: {output}")


def demo(args, root):
    import cv2
    from ultralytics import YOLO

    if args.weights:
        weights = Path(args.weights).resolve()
        imgsz = args.imgsz or 512
    else:
        metadata_file = root / "deploy" / "deployment.json"
        if not metadata_file.is_file():
            raise ValueError("Run export first or pass --weights with a trained .pt or exported .onnx file.")
        deployment = json.loads(metadata_file.read_text(encoding="utf-8"))
        weights = metadata_file.parent / deployment["file"]
        imgsz = args.imgsz or deployment["imgsz"]
    if not weights.is_file():
        raise ValueError(f"Missing weights: {weights}")
    device = "cpu" if args.device == "auto" and weights.suffix == ".onnx" else get_device(args.device)
    source = int(args.source) if args.source.isdecimal() else args.source
    if isinstance(source, str) and not Path(source).is_file():
        raise ValueError(f"Video file not found: {source}")
    destination = Path(args.save).resolve() if args.save else None
    if destination and (destination.exists() or destination.suffix.lower() != ".mp4"):
        raise ValueError("Use a new .mp4 path for --save.")

    model = YOLO(str(weights), task="detect")
    capture = cv2.VideoCapture(source)
    writer = None
    frames = 0
    total_seconds = smooth_fps = 0.0
    title = "Hand gesture detection - Q to close"
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open {source}. Check camera permissions or the video file.")
        reported_fps = capture.get(cv2.CAP_PROP_FPS)
        source_fps = reported_fps if reported_fps > 0 else 30.0
        if not args.headless:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title, 960, 620)
        while True:
            start = time.perf_counter()
            ok, frame = capture.read()
            if not ok:
                break
            result = model.predict(frame, imgsz=imgsz, device=device, conf=args.conf, verbose=False)[0]
            annotated = result.plot()
            if destination and writer is None:
                destination.parent.mkdir(parents=True, exist_ok=True)
                h, w = annotated.shape[:2]
                writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), source_fps, (w, h))
                if not writer.isOpened():
                    raise ValueError(f"Cannot write {destination}")
            elapsed = time.perf_counter() - start
            if frames:  # First inference also initializes the backend.
                total_seconds += elapsed
                current_fps = 1 / max(elapsed, 1e-6)
                smooth_fps = 0.85 * smooth_fps + 0.15 * current_fps if smooth_fps else current_fps
            frames += 1
            cv2.putText(annotated, f"{weights.stem} | {smooth_fps:.1f} processing FPS", (12, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 4, cv2.LINE_AA)
            cv2.putText(annotated, f"{weights.stem} | {smooth_fps:.1f} processing FPS", (12, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
            if writer:
                writer.write(annotated)
            if not args.headless:
                cv2.imshow(title, annotated)
                delay = max(1, round(1000 * (1 / source_fps - (time.perf_counter() - start)))) if isinstance(source, str) else 1
                if cv2.waitKey(delay) & 0xFF in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        capture.release()
        if writer:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()
    if not frames:
        raise ValueError(f"No frames read from {source}.")
    print(f"Processed {frames} frames. Model: {weights.name}. Device: {device}.")
    if total_seconds > 0:
        print(f"Mean processing speed after warm-up: {(frames - 1) / total_seconds:.1f} FPS.")
    if destination:
        print(f"Saved annotated video: {destination}")
