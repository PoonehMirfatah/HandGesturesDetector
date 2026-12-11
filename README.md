# Hand Gesture Detection with YOLO26

A computer vision project that detects hand gestures in webcam streams and video files. It draws a bounding box around each detection and displays the gesture, hand side, and confidence score.

The detector recognizes **15 gesture types across 28 classes**. Each of the 13 one-handed gestures has a left and a right class. Wave and Steepling each use one class and one box around both hands. Stop Sign and Extended Thumb share the `open_palm` class. Left and right refer to the performer's hands.

## Results

YOLO26 Nano, Small, and Medium were fine-tuned on the same dataset using COCO-pretrained weights. Each model trained for 30 epochs at 416 px with batch size 16, AdamW, and seed 42 on an NVIDIA GeForce RTX 3070 Laptop GPU. Horizontal and vertical flip augmentation were disabled to preserve hand orientation and labels.

| Model | Validation mAP50–95 | Test mAP50–95 | Test mAP50 |
| --- | ---: | ---: | ---: |
| YOLO26n | 72.44% | 81.62% | 98.49% |
| **YOLO26s** | **75.13%** | **83.86%** | **98.93%** |
| YOLO26m | 75.04% | 84.92% | 99.24% |

YOLO26s was selected for deployment because it scored highest on validation mAP50–95. YOLO26m achieved the highest score on the held-out test session. For YOLO26s, mean test AP50–95 was **83.84%** for left-hand classes, **83.72%** for right-hand classes, and **84.98%** for two-handed classes. The exported YOLO26s model averaged **28.5 frames per second** after warm-up on the laptop CPU in a recorded-video run.

The recordings include one performer. The held-out session measures performance across recording conditions for that performer. Performance on other people was outside the scope of this evaluation.

## Install

Use Python 3.11 or later. Run the following commands in PowerShell from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For GPU training, use a CUDA-enabled PyTorch build compatible with your NVIDIA setup. `--device 0` selects the first CUDA GPU. Use `--device cpu` for CPU training and evaluation. The exported ONNX demo runs on CPU by default.

The repository contains the source code. The original recordings, prepared dataset, generated reports, and trained weights are kept outside Git. To run the demo on a fresh checkout, supply a compatible trained model or prepare data, train, and export a model using the steps below.

## Run the demo

If you have the exported model and its metadata in `runs/gestures/deploy/`, double-click [Run_Webcam.bat](Run_Webcam.bat) on Windows or run the first command below. Change `--source 0` to `--source 1` to try a different camera. Press **Q** or **Esc** to close the preview.

```powershell
.\Run_Webcam.bat --source 0
.\Run_Webcam.bat --source input.mp4 --save annotated.mp4
```

The video command expects an existing input file and creates a new output file. For a standalone ONNX model from this project, provide its path and input size explicitly. The reported YOLO26s model was exported at 416 px.

```powershell
.\.venv\Scripts\python.exe -m hand_gestures demo --source 0 --weights path/to/yolo26s.onnx --imgsz 416
```

## Prepare a dataset

The original experiment used 145 self-recorded clips from five independent sessions. Frames were sampled at 2 fps and grouped by session before training. Landmark-based MediaPipe proposals helped locate hands, and flagged frames and samples from each clip were visually reviewed. After excluding 68 ambiguous or incomplete frames, the dataset contained 2,362 images.

| Split | Sessions | Clips | Images | Labeled boxes | Background images |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | 01–03 | 87 | 1,446 | 1,375 | 71 |
| Validation | 04 | 29 | 432 | 410 | 22 |
| Test | 05 | 29 | 484 | 462 | 22 |

To build a new dataset, initialize the directory tree and list the class names.

```powershell
.\.venv\Scripts\python.exe -m hand_gestures init-recordings
.\.venv\Scripts\python.exe -m hand_gestures classes
```

Place each video under `recordings/<split>/<session>/<class>/<clip>.mp4`, for example `recordings/train/session_01/thumbs_up_left/clip01.mp4`. Keep each session in one split and include clips with no target gesture in the `background` folders.

```powershell
.\.venv\Scripts\python.exe -m hand_gestures extract --sample-fps 2
.\.venv\Scripts\python.exe -m hand_gestures annotate
.\.venv\Scripts\python.exe -m hand_gestures check-data
```

For mirrored recordings, add `--mirror-session <session_name>` during extraction. The original iPhone footage used `--mirror-session session_03`. In the annotator, drag to draw a box, use **Space** to save, **B** for a background frame, and **X** to exclude an unusable frame. The dataset checker validates class coverage, box coordinates, and split isolation before generating the YOLO configuration. See the [dataset guide in Persian](DATASET_GUIDE.md) for recording examples and the full set of annotation controls.

## Train, evaluate, and export

```powershell
.\.venv\Scripts\python.exe -m hand_gestures train --models n s m --epochs 30 --imgsz 416 --batch 16 --device 0
.\.venv\Scripts\python.exe -m hand_gestures evaluate --device 0
.\.venv\Scripts\python.exe -m hand_gestures export
```

Training loads the matching COCO checkpoint and fine-tunes it on the gesture dataset. The initial weights may be downloaded on the first run. If memory is limited, lower the batch size and use a new `--run` directory. Pass the same `--run` path to evaluation, export, and the demo.

| Output path | Contents |
| --- | --- |
| `runs/gestures/train/<model>/` | Training curves, logs, and best checkpoints |
| `runs/gestures/report/` | Model comparison, metrics, and selected checkpoint metadata |
| `runs/gestures/evaluation/test/<model>/` | Per-class, per-gesture, and per-side results, PR curves, and confusion matrices |
| `runs/gestures/deploy/` | The selected model in ONNX format and its deployment metadata |
