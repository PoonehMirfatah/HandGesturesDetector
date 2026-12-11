"""Extract video frames and check the YOLO dataset before training."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from uuid import uuid4

from .classes import BACKGROUND, CLASS_IDS, CLASS_NAMES, SPLITS

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
DEFAULT_FOLDERS = {
    "train": ("session_01", "session_02", "session_03"),
    "val": ("session_04",),
    "test": ("session_05",),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def init_recordings(root):
    for split, sessions in DEFAULT_FOLDERS.items():
        for session in sessions:
            for class_name in (*CLASS_NAMES, BACKGROUND):
                (root / split / session / class_name).mkdir(parents=True, exist_ok=True)
    print(f"Recording folders ready: {root.resolve()}")


def find_recordings(root):
    videos = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    if not videos:
        raise ValueError(f"No videos in {root}. See DATASET_GUIDE.md.")
    sessions = {}
    for video in videos:
        parts = video.relative_to(root).parts
        if (len(parts) != 4 or parts[0] not in SPLITS
                or parts[2] not in (*CLASS_NAMES, BACKGROUND)):
            raise ValueError(f"Use split/session/class/clip.mp4 for {video}")
        split, session, _, _ = parts
        if sessions.setdefault(session.casefold(), split) != split:
            raise ValueError(f"Session {session} appears in more than one split.")
    return videos


def extract_frames(recordings, root, sample_fps, mirror_sessions=None):
    import cv2

    manifest_path = root / "extraction.json"
    manifest = {"sample_fps": sample_fps, "clips": {}}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["sample_fps"] != sample_fps:
            raise ValueError("Choose a new --data directory to change the sampling rate.")
    videos = find_recordings(recordings)
    available_sessions = {p.relative_to(recordings).parts[1] for p in videos}
    mirrored_sessions = set(manifest.get("mirrored_sessions", [])) if mirror_sessions is None else set(mirror_sessions)
    if mirrored_sessions - available_sessions:
        raise ValueError(f"Unknown recording sessions: {', '.join(sorted(mirrored_sessions - available_sessions))}")
    hashes = {}
    destinations = set()
    pending = []
    for video in videos:
        relative = video.relative_to(recordings)
        key = relative.as_posix()
        folder = relative.with_suffix("")
        mirror = relative.parts[1] in mirrored_sessions
        if folder.as_posix().casefold() in destinations:
            raise ValueError(f"Rename {video.name}. Clip stems must be unique in each class folder.")
        destinations.add(folder.as_posix().casefold())
        source_hash = digest(video)
        if source_hash in hashes:
            raise ValueError(f"Duplicate video: {video} and {hashes[source_hash]}")
        hashes[source_hash] = video
        old = manifest["clips"].get(key)
        if old and old["sha256"] != source_hash:
            raise ValueError(f"{video} changed after extraction. Use a new --data directory.")
        if old and old.get("mirrored", False) != mirror:
            if any(list((root / directory / folder).glob("*.txt")) for directory in ("labels", "proposals", "ignored")):
                raise ValueError(f"{video} already has annotations. Use a new --data directory to change its mirroring.")
        if not old or old.get("mirrored", False) != mirror:
            pending.append((video, folder, key, source_hash, mirror))

    missing = set(manifest["clips"]) - {p.relative_to(recordings).as_posix() for p in videos}
    if missing:
        raise ValueError(f"Previously extracted clip is missing from recordings: {sorted(missing)[0]}")

    manifest["mirrored_sessions"] = sorted(mirrored_sessions)
    for video, folder, key, source_hash, mirror in pending:
        output = root / "images" / folder
        output.mkdir(parents=True, exist_ok=True)
        capture = cv2.VideoCapture(str(video))
        count = 0
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or not (fps > 0):
                raise ValueError(f"Cannot read video or its frame rate: {video}")
            interval = max(1.0, fps / sample_fps)
            next_sample = 0.0
            frame_index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_index >= round(next_sample):
                    if mirror:
                        frame = cv2.flip(frame, 1)
                    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    if not ok:
                        raise ValueError(f"Could not encode frame {frame_index} of {video}")
                    (output / f"{frame_index:06d}.jpg").write_bytes(encoded.tobytes())
                    count += 1
                    next_sample += interval
                frame_index += 1
        finally:
            capture.release()
        if count == 0:
            raise ValueError(f"No decodable frames in {video}")
        manifest["clips"][key] = {"sha256": source_hash, "frames": count, "mirrored": mirror}
        write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")
        print(f"{key}: {count} frames")
    print(f"Extracted data: {root.resolve()} ({len(manifest['clips'])} source clips)")


def image_paths(root, split):
    return sorted((root / "images" / split).rglob("*.jpg"))


def sidecar(root, image, folder="labels"):
    relative = image.relative_to(root / "images")
    return (root / folder / relative).with_suffix(".txt")


def parse_labels(path):
    """Read normalized YOLO xywh, rejecting invalid boxes and class IDs."""
    boxes = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            class_text, *coordinates = line.split()
            class_id = int(class_text)
            x, y, w, h = map(float, coordinates)
        except ValueError as error:
            raise ValueError(f"{path}:{line_no}: expected class x_center y_center width height") from error
        valid = (
            0 <= class_id < len(CLASS_NAMES) and 0 < w <= 1 and 0 < h <= 1
            and -1e-6 <= x - w / 2 < x + w / 2 <= 1 + 1e-6
            and -1e-6 <= y - h / 2 < y + h / 2 <= 1 + 1e-6
        )
        if not valid:
            raise ValueError(f"{path}:{line_no}: invalid class or box outside the image")
        box = (class_id, x, y, w, h)
        if box in boxes:
            raise ValueError(f"{path}:{line_no}: duplicate box")
        boxes.append(box)
    return boxes


def check_dataset(root):
    """Create split lists and YAML only after every included image has been reviewed."""
    signature = hashlib.sha256("\n".join(CLASS_NAMES).encode())
    image_splits = {}
    sessions = {}
    summary = {}
    splits = {}
    errors = []
    for split in SPLITS:
        files = []
        counts = Counter()
        clips = set()
        negatives = ignored = instances = 0
        for image in image_paths(root, split):
            if sidecar(root, image, "ignored").exists():
                ignored += 1
                continue
            rel = image.relative_to(root / "images")
            if len(rel.parts) != 5:
                errors.append(f"Expected split/session/class/clip/frame.jpg: {image}")
                continue
            session, hint = rel.parts[1:3]
            if hint not in (*CLASS_NAMES, BACKGROUND):
                errors.append(f"Unknown recording class folder: {image}")
            if sessions.setdefault(session.casefold(), split) != split:
                errors.append(f"Session {session} also appears outside {split}")
            label = sidecar(root, image)
            if not label.is_file():
                errors.append(f"Unreviewed image: {image}")
                continue
            try:
                boxes = parse_labels(label)
            except ValueError as error:
                errors.append(str(error))
                continue
            image_hash = digest(image)
            previous = image_splits.setdefault(image_hash, split)
            if previous != split:
                errors.append(f"Identical image in {previous} and {split}: {image}")
            signature.update(f"{rel.as_posix()}\n{image_hash}\n{digest(label)}\n".encode())
            files.append(f"./{image.relative_to(root).as_posix()}")
            clips.add(rel.parent.as_posix())
            counts.update(CLASS_NAMES[box[0]] for box in boxes)
            instances += len(boxes)
            negatives += not boxes
        if not files:
            errors.append(f"No reviewed images in {split}")
        else:
            missing_classes = [name for name in CLASS_NAMES if counts[name] == 0]
            if missing_classes:
                errors.append(f"{split}: missing class instances for {', '.join(missing_classes)}")
        splits[split] = files
        summary[split] = {"images": len(files), "instances": instances, "negative_images": negatives,
                          "ignored_images": ignored, "clips": len(clips), "classes": dict(counts)}
    if errors:
        remainder = f"\n... plus {len(errors) - 12} more issues" if len(errors) > 12 else ""
        raise ValueError("\n".join(errors[:12]) + remainder)

    revision = signature.hexdigest()
    revision_file = root / "data.sha256"
    # A coordinate edit can keep the file size that Ultralytics uses for cache checks.
    if not revision_file.exists() or revision_file.read_text(encoding="ascii").strip() != revision:
        for cache in (root / "labels").rglob("*.cache"):
            cache.unlink(missing_ok=True)
        write_text(revision_file, revision + "\n")
    for split, files in splits.items():
        write_text(root / f"{split}.txt", "\n".join(files) + "\n")
    yaml_lines = [f"path: {json.dumps(root.resolve().as_posix(), ensure_ascii=False)}"]
    yaml_lines.extend(f"{split}: {split}.txt" for split in SPLITS)
    yaml_lines.extend(["names:", *[f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)]])
    yaml_path = root / "data.yaml"
    write_text(yaml_path, "\n".join(yaml_lines) + "\n")
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("class", *SPLITS))
        for name in CLASS_NAMES:
            writer.writerow([name, *(summary[split]["classes"][name] for split in SPLITS)])
        for total in ("images", "instances", "negative_images", "ignored_images", "clips"):
            writer.writerow([total, *(summary[split][total] for split in SPLITS)])
    return yaml_path, revision, summary
