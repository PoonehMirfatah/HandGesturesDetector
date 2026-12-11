"""Fine-tune YOLO26 variants with a common configuration."""

import json
import time

from .dataset import check_dataset, write_text

MODEL_SIZES = {"n": "Nano", "s": "Small", "m": "Medium", "l": "Large", "x": "Extra Large"}


def model_name(size):
    return f"yolo26{size}"


def get_device(device):
    import torch

    if device == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return device


def read_experiment(root, data_root):
    yaml, signature, summary = check_dataset(data_root)
    config_path = root / "experiment.json"
    if not config_path.is_file():
        raise ValueError(f"No experiment at {root}. Run train first.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["dataset_signature"] != signature:
        raise ValueError("The dataset changed after training. Use a new --run directory.")
    return yaml, config, summary


def train(args, root, data_root):
    import torch
    import ultralytics
    from ultralytics import YOLO

    yaml, signature, _ = check_dataset(data_root)
    device = get_device(args.device)
    config_path = root / "experiment.json"
    settings = {
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "seed": args.seed,
        "device": device,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "patience": 0,
        "deterministic": True,
        "close_mosaic": 10 if args.epochs > 10 else 0,
        # A flip changes handedness, but Ultralytics keeps the original class ID.
        "fliplr": 0.0,
        "flipud": 0.0,
    }
    config = {"dataset_signature": signature, "settings": settings, "ultralytics": ultralytics.__version__,
              "torch": str(torch.__version__), "training_device": torch.cuda.get_device_name(int(device))
              if device.isdigit() and torch.cuda.is_available() else device}
    if config_path.is_file():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != config:
            raise ValueError("This run uses different data, software, or training options. Use a new --run directory.")
    else:
        write_text(config_path, json.dumps(config, indent=2) + "\n")

    train_root = (root / "train").resolve()
    print(f"Training on {config['training_device']} with {yaml}")
    for size in dict.fromkeys(args.models):
        name = model_name(size)
        folder = train_root / name
        best = folder / "weights" / "best.pt"
        last = folder / "weights" / "last.pt"
        finished = folder / "training_summary.json"
        if finished.is_file() and best.is_file():
            print(f"Already trained: {name}")
            continue
        start = time.perf_counter()
        if last.is_file():
            previous = YOLO(str(last))
            if previous.ckpt.get("optimizer") is None:
                if not best.is_file():
                    raise ValueError(f"No resumable or best checkpoint for {name}. Use a new --run directory.")
                print(f"Recovered finished checkpoint: {name}")
            else:
                previous.train(resume=True, data=str(yaml))
            del previous
        else:
            print(f"\n{name} ({MODEL_SIZES[size]}): fine-tune public COCO weights")
            model = YOLO(f"{name}.pt")
            model.train(data=str(yaml), project=str(train_root), name=name, exist_ok=True, plots=True, **settings)
            del model
        if not best.is_file():
            raise ValueError(f"{name} did not produce best.pt.")
        end = time.perf_counter()
        write_text(finished, json.dumps({"model": name, "last_invocation_seconds": round(end - start, 2)}, indent=2) + "\n")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
