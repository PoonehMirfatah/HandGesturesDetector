"""One shared class order for recording, YOLO labels, and evaluation."""

GESTURES = (
    ("wave", "both"),
    ("thumbs_up", "single"),
    ("thumbs_down", "single"),
    ("victory", "single"),
    ("rock_on", "single"),
    ("open_palm", "single"),
    ("pointing", "single"),
    ("ok", "single"),
    ("come_here", "single"),
    ("shaka", "single"),
    ("knocking_fist", "single"),
    ("pinching", "single"),
    ("hush", "single"),
    ("fingers_crossed", "single"),
    ("steepling", "both"),
)

# Right/left is the performer's own hand in a non-mirrored source frame.
CLASS_INFO = tuple(
    (gesture, side)
    for gesture, kind in GESTURES
    for side in (("left", "right") if kind == "single" else ("both",))
)
CLASS_NAMES = tuple(f"{gesture}_{side}" for gesture, side in CLASS_INFO)
CLASS_IDS = {name: index for index, name in enumerate(CLASS_NAMES)}
BACKGROUND = "background"
SPLITS = ("train", "val", "test")

