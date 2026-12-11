"""Local mouse-based annotation with one-frame-at-a-time review."""

from .classes import CLASS_IDS, CLASS_NAMES, SPLITS
from .dataset import image_paths, parse_labels, sidecar, write_text

WINDOW = "Hand gesture labeling"


def load_image(path):
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


class LabelFrame:
    def __init__(self, image, boxes, hint):
        import cv2
        import numpy as np

        h, w = image.shape[:2]
        scale = min(1.0, 870 / w, 550 / h)
        self.width, self.height = max(1, round(w * scale)), max(1, round(h * scale))
        self.boxes = list(boxes)
        self.active_class = CLASS_IDS.get(hint, 0)
        self.start = self.end = None
        self.menu = False
        self.base = np.full((self.height + 138, max(900, self.width), 3), 28, dtype=np.uint8)
        self.base[:self.height, :self.width] = cv2.resize(image, (self.width, self.height))

    def mouse(self, event, x, y, flags, user_data):
        import cv2

        if self.menu:
            if event == cv2.EVENT_LBUTTONDOWN:
                row = (y - 26) // 30
                col = x // 440
                index = row + col * 14
                if 0 <= row < 14 and 0 <= col < 2 and index < len(CLASS_NAMES):
                    self.active_class = index
                    self.menu = False
            return
        point = (max(0, min(x, self.width)), max(0, min(y, self.height)))
        if event == cv2.EVENT_LBUTTONDOWN and x < self.width and y < self.height:
            self.start = self.end = point
        elif event == cv2.EVENT_MOUSEMOVE and self.start is not None:
            self.end = point
        elif event == cv2.EVENT_LBUTTONUP and self.start is not None:
            x1, x2 = sorted((self.start[0], point[0]))
            y1, y2 = sorted((self.start[1], point[1]))
            if x2 - x1 >= 4 and y2 - y1 >= 4:
                self.boxes.append((self.active_class, (x1 + x2) / (2 * self.width),
                                   (y1 + y2) / (2 * self.height), (x2 - x1) / self.width,
                                   (y2 - y1) / self.height))
            self.start = self.end = None

    def draw(self, banner, status):
        import cv2
        import numpy as np

        canvas = self.base.copy()
        color = (106, 224, 153)
        if self.menu:
            canvas = np.full((475, 900, 3), 28, dtype=np.uint8)
            cv2.putText(canvas, "Click a class or press M to return", (12, 19),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
            for index, name in enumerate(CLASS_NAMES):
                x, y = 12 + (index // 14) * 440, 48 + (index % 14) * 30
                cv2.putText(canvas, name, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.53,
                            color if index == self.active_class else (235, 235, 235), 1, cv2.LINE_AA)
            return canvas
        for class_id, x, y, w, h in self.boxes:
            start = (round((x - w / 2) * self.width), round((y - h / 2) * self.height))
            end = (round((x + w / 2) * self.width), round((y + h / 2) * self.height))
            cv2.rectangle(canvas, start, end, color, 2)
            cv2.putText(canvas, CLASS_NAMES[class_id], (start[0], max(15, start[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.49, color, 2, cv2.LINE_AA)
        if self.start is not None:
            cv2.rectangle(canvas, self.start, self.end, (90, 205, 255), 2)
        lines = (
            banner[:135],
            f"Class: {CLASS_NAMES[self.active_class]}    Boxes: {len(self.boxes)}    {status}",
            "[drag] box   [M] classes   [U] undo last   [C] copy previous saved boxes (same clip)",
            "[Space] save boxes & next   [B] save empty & next   [X] exclude frame",
            "[J/K] previous/next without saving   [Q] quit",
        )
        for index, line in enumerate(lines):
            cv2.putText(canvas, line, (11, self.height + 23 + index * 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.51, (230, 230, 230), 1, cv2.LINE_AA)
        return canvas


def annotate(root, selected_split, review=False, clip_filter=""):
    import cv2

    all_images = [
        path for split in SPLITS if selected_split in ("all", split) for path in image_paths(root, split)
        if clip_filter.casefold() in path.relative_to(root / "images").parent.as_posix().casefold()
    ]
    images = [
        path for path in all_images
        if review or (not sidecar(root, path).exists() and not sidecar(root, path, "ignored").exists())
    ]
    if not images:
        print("No matching frames need review. Run extract first or add --review.")
        return
    previous_image = {path: old for old, path in zip(all_images, all_images[1:]) if old.parent == path.parent}
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    index = 0
    try:
        while 0 <= index < len(images):
            path = images[index]
            relative = path.relative_to(root / "images")
            label = sidecar(root, path)
            ignored = sidecar(root, path, "ignored")
            proposal = sidecar(root, path, "proposals")
            if label.exists():
                boxes, status = parse_labels(label), "SAVED"
            elif proposal.is_file():
                boxes, status = parse_labels(proposal), "SUGGESTION - review before saving"
            else:
                boxes, status = [], "UNREVIEWED"
            if ignored.exists():
                status = "EXCLUDED"
            frame = LabelFrame(load_image(path), boxes, relative.parts[2])
            cv2.setMouseCallback(WINDOW, frame.mouse)
            movement, quit_session = review_frame(root, frame, label, ignored,
                                                  previous_image.get(path), f"{index + 1}/{len(images)}  {relative.as_posix()}",
                                                  status)
            if quit_session:
                break
            index = max(0, index + movement)
    finally:
        cv2.destroyAllWindows()
    print("Saved labels are in", root / "labels")


def review_frame(root, frame, label, ignored, previous, banner, status):
    import cv2

    while True:
        cv2.imshow(WINDOW, frame.draw(banner, status))
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return 0, True
        if key == ord("m"):
            frame.menu = not frame.menu
        if frame.menu:
            continue
        if key == ord("u") and frame.boxes:
            frame.boxes.pop()
        if key == ord("c") and previous and not sidecar(root, previous, "ignored").exists():
            previous_label = sidecar(root, previous)
            if previous_label.is_file():
                frame.boxes = parse_labels(previous_label)
                status = "COPIED - check the boxes before saving"
        if key == ord("x"):
            write_text(ignored, "Excluded during manual review.\n")
            return 1, False
        if key == ord("b") or (key == 32 and frame.boxes):
            boxes = [] if key == ord("b") else frame.boxes
            rows = [
                f"{class_id} " + " ".join(f"{value:.8f}" for value in coordinates)
                for class_id, *coordinates in boxes
            ]
            write_text(label, "".join(row + "\n" for row in rows))
            ignored.unlink(missing_ok=True)
            return 1, False
        if key == 32:
            status = "Draw a box first or press B if there is no target."
        if key in (ord("j"), ord("k")):
            return (-1 if key == ord("j") else 1), False
