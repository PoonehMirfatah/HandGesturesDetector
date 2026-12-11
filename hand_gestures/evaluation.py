"""Evaluate checkpoints and write comparable, readable detection reports."""

import csv
import json
from collections import Counter
from statistics import mean

from .classes import CLASS_INFO, CLASS_NAMES, GESTURES
from .dataset import digest, write_text
from .training import MODEL_SIZES, get_device, model_name, read_experiment

VALIDATION_CONFIDENCE = 0.001


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def per_class(metrics, counts):
    box = metrics.box
    indices = {int(class_id): index for index, class_id in enumerate(box.ap_class_index)}
    rows = []
    for class_id, (gesture, side) in enumerate(CLASS_INFO):
        name = CLASS_NAMES[class_id]
        index = indices.get(class_id)
        values = (box.p[index], box.r[index], box.f1[index], box.ap50[index], box.ap[index]) if index is not None else (0,) * 5
        rows.append({
            "class": name, "gesture": gesture, "side": side, "instances": counts.get(name, 0),
            **dict(zip(("precision", "recall", "f1", "ap50", "ap50_95"), map(float, values))),
        })
    return rows


def group_scores(rows, field, values):
    table = []
    for value in values:
        group = [row for row in rows if row[field] == value and row["instances"]]
        if group:
            table.append({
                field: value, "classes": len(group), "instances": sum(row["instances"] for row in group),
                "mean_class_ap50": mean(row["ap50"] for row in group),
                "mean_class_ap50_95": mean(row["ap50_95"] for row in group),
            })
    return table


def confusion_details(metrics, destination):
    """Collapse the native YOLO confusion matrix by gesture and by hand side."""
    matrix = metrics.confusion_matrix.matrix
    count = len(CLASS_NAMES)
    sides = ("left", "right", "both", "missed")
    by_side = Counter()
    mistakes = []
    matched = correct_gesture = matched_single = correct_side = correct_joint = 0
    for truth, (actual_gesture, actual_side) in enumerate(CLASS_INFO):
        by_side[actual_side, "missed"] += int(matrix[count, truth])
        for pred, (gesture, side) in enumerate(CLASS_INFO):
            amount = int(matrix[pred, truth])
            by_side[actual_side, side] += amount
            matched += amount
            correct_gesture += amount * (gesture == actual_gesture)
            correct_joint += amount * (pred == truth)
            if actual_side != "both":
                matched_single += amount
                correct_side += amount * (side == actual_side)
            if amount and pred != truth:
                mistakes.append({"actual": CLASS_NAMES[truth], "predicted": CLASS_NAMES[pred], "count": amount})
    write_csv(destination / "side_confusion.csv", [
        {"actual": actual, **{pred: by_side[actual, pred] for pred in sides},
         "total": sum(by_side[actual, pred] for pred in sides)}
        for actual in sides[:-1]
    ])
    if mistakes:
        write_csv(destination / "common_errors.csv", sorted(mistakes, key=lambda row: -row["count"]))
    else:
        write_text(destination / "common_errors.csv", "actual,predicted,count\n")
    return {
        "matched": matched,
        "correct_joint_in_matches": correct_joint,
        "correct_gesture_in_matches": correct_gesture,
        "matched_single_hand": matched_single,
        "correct_side_in_single_hand_matches": correct_side,
        "missed": int(matrix[count, :count].sum()),
        "unmatched_predictions": int(matrix[:count, count].sum()),
    }


def evaluate_split(checkpoint, name, split, root, yaml, settings, counts, device):
    from ultralytics import YOLO

    report_dir = root / "evaluation" / split / name
    model = YOLO(str(checkpoint))
    if list(model.names.values()) != list(CLASS_NAMES):
        raise ValueError(f"Unexpected class order in {checkpoint}")
    metrics = model.val(data=str(yaml), split=split, imgsz=settings["imgsz"], batch=settings["batch"],
                        device=device, workers=settings["workers"], conf=VALIDATION_CONFIDENCE,
                        plots=True, verbose=False,
                        project=str(report_dir.parent), name=name, exist_ok=True)
    rows = per_class(metrics, counts)
    write_csv(report_dir / "per_class.csv", rows)
    gesture_rows = group_scores(rows, "gesture", [gesture for gesture, _ in GESTURES])
    side_rows = group_scores(rows, "side", ["left", "right", "both"])
    write_csv(report_dir / "per_gesture.csv", gesture_rows)
    write_csv(report_dir / "per_side.csv", side_rows)
    diagnostics = confusion_details(metrics, report_dir)
    write_text(report_dir / "diagnostics.json", json.dumps(diagnostics, indent=2) + "\n")
    inf = float(metrics.speed["inference"])
    total = sum(float(metrics.speed[phase]) for phase in ("preprocess", "inference", "postprocess"))
    return {
        "model": name, "split": split, "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
        "macro_f1": mean(row["f1"] for row in rows), "map50": float(metrics.box.map50),
        "map75": float(metrics.box.map75), "map50_95": float(metrics.box.map),
        "left_map50_95": side_rows[0]["mean_class_ap50_95"],
        "right_map50_95": side_rows[1]["mean_class_ap50_95"],
        "both_map50_95": side_rows[2]["mean_class_ap50_95"],
        "inference_ms": inf, "pipeline_ms": total, "checkpoint_mib": checkpoint.stat().st_size / 1024**2,
        **diagnostics,
    }


def compare_plot(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tests = [row for row in rows if row["split"] == "test"]
    names = [row["model"] for row in tests]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), layout="constrained")
    accuracy_bars = axes[0].bar(names, [100 * row["map50_95"] for row in tests], color="#16736b")
    axes[0].bar_label(accuracy_bars, fmt="%.2f", padding=3)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("mAP50-95 (%)")
    time_bars = axes[1].bar(names, [row["pipeline_ms"] for row in tests], color="#394e7c")
    axes[1].bar_label(time_bars, fmt="%.2f", padding=3)
    axes[1].margins(y=0.12)
    axes[1].set_ylabel("Pipeline time (ms / test image)")
    for axis in axes:
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
    fig.suptitle("YOLO26 on the held-out test set")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def write_report(path, config, dataset_stats, rows, selected, device):
    settings = config["settings"]
    lines = [
        "# Hand gesture detection results", "",
        f"Selected on validation mAP50-95: **{selected['model']}**. Ties use validation inference time.",
        f"Training hardware: {config['training_device']}. Evaluation device: {device}.",
        f"Ultralytics {config['ultralytics']}, PyTorch {config['torch']}.",
        f"COCO pretrained weights; {settings['epochs']} epochs, {settings['imgsz']} px, "
        f"batch {settings['batch']}, seed {settings['seed']}, AdamW. Horizontal and vertical flips disabled.",
        "", "## Dataset", "",
        "| Split | Images | Instances | Negative images | Excluded images | Source clips |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split, stats in dataset_stats.items():
        lines.append(f"| {split} | {stats['images']} | {stats['instances']} | {stats['negative_images']} | "
                     f"{stats['ignored_images']} | {stats['clips']} |")
    lines += [
        "", "## Accuracy and speed", "",
        "| Model | Split | Precision | Recall | Macro F1 | mAP50 | mAP75 | mAP50-95 | Inference ms | Pipeline ms | MiB |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        accuracy = " | ".join(f"{row[key]:.2%}" for key in ("precision", "recall", "macro_f1", "map50", "map75", "map50_95"))
        lines.append(f"| {row['model']} | {row['split']} | {accuracy} | {row['inference_ms']:.2f} | "
                     f"{row['pipeline_ms']:.2f} | {row['checkpoint_mib']:.2f} |")
    lines += [
        "", "![Test comparison](comparison.png)", "",
        "Pipeline time combines preprocessing, inference, and postprocessing at the evaluation batch size. "
        "The webcam demo measures frame processing separately.",
        "", "## Handedness on test", "",
        "| Model | Left mean AP50-95 | Right mean AP50-95 | Both mean AP50-95 | Correct side / matched single hand | Missed | Unmatched predictions |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in (row for row in rows if row["split"] == "test"):
        lines.append(f"| {row['model']} | {row['left_map50_95']:.2%} | {row['right_map50_95']:.2%} | "
                     f"{row['both_map50_95']:.2%} | {row['correct_side_in_single_hand_matches']}/{row['matched_single_hand']} | "
                     f"{row['missed']} | {row['unmatched_predictions']} |")
    lines += [
        "", "Per-gesture and per-side AP values average the constituent classes' AP. "
        "A left/right mix-up remains an error in these AP values.",
        f"Side diagnostics use the Ultralytics confusion matrix (confidence > {VALIDATION_CONFIDENCE:g} and IoU > 0.50). "
        "The side numerator counts correct sides for matched single-hand targets, even if the gesture differs. "
        "Missed hands and unmatched predictions are reported separately.",
        "", "## Evidence by model", "",
        "Open the test folder for per-class, per-gesture and per-side CSVs, common errors, PR and F1 curves, "
        "the confusion matrix, and example predictions. The training folder contains the loss and validation curves.",
    ]
    for row in (row for row in rows if row["split"] == "test"):
        name = row["model"]
        lines.append(f"- {name} [test files](../evaluation/test/{name}/) · [training files](../train/{name}/)")
    write_text(path, "\n".join(lines) + "\n")


def evaluate(args, root, data_root):
    yaml, config, summary = read_experiment(root, data_root)
    settings = config["settings"]
    device = get_device(args.device)
    checkpoints = {}
    for size in MODEL_SIZES:
        name = model_name(size)
        folder = root / "train" / name
        checkpoint = folder / "weights" / "best.pt"
        if (folder / "training_summary.json").is_file() and checkpoint.is_file():
            checkpoints[name] = checkpoint
    if not checkpoints:
        raise ValueError("No completed checkpoint. Run train first.")
    if len(checkpoints) == 1:
        print("Only one trained scale found. Train more scales for a model comparison.")

    val_rows = [evaluate_split(path, name, "val", root, yaml, settings, summary["val"]["classes"], device)
                for name, path in checkpoints.items()]
    selected = max(val_rows, key=lambda row: (row["map50_95"], -row["inference_ms"]))
    selection = {"model": selected["model"], "val_map50_95": selected["map50_95"],
                 "checkpoint_sha256": digest(checkpoints[selected["model"]]), "imgsz": settings["imgsz"]}
    print(f"Selected on validation: {selected['model']}")
    test_rows = [evaluate_split(path, name, "test", root, yaml, settings, summary["test"]["classes"], device)
                 for name, path in checkpoints.items()]
    report = root / "report"
    report.mkdir(parents=True, exist_ok=True)
    rows = val_rows + test_rows
    write_csv(report / "comparison.csv", rows)
    compare_plot(report / "comparison.png", rows)
    write_report(report / "report.md", config, summary, rows, selected, device)
    write_text(report / "selection.json", json.dumps(selection, indent=2) + "\n")
    print(f"Reports ready: {report.resolve()}")
