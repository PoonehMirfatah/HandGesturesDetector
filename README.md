# سامانهٔ تشخیص ژست دست با YOLO26

پروژهٔ دوم مبانی یادگیری عمیق. برنامه ژست دست را در هر فریم پیدا می‌کند، دور آن کادر می‌کشد و ژست و سمت دست را نمایش می‌دهد. پروژه ۱۵ ژست تصویری و ۲۸ برچسب تشخیص دارد. Stop Sign و Extended Thumb در `open_palm` ادغام شده‌اند. Wave و Steepling هر کدام یک کلاس و یک کادر دودستی دارند.

## راه‌اندازی

Python 3.11 یا بالاتر لازم است. در PowerShell از ریشهٔ پروژه محیط مجزا بساز و وابستگی‌ها را نصب کن.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

برای GPU این دستگاه (RTX 3070 Laptop با درایور 566.07)، PyTorch با CUDA 12.6 مناسب است. در یک محیط تازه، این دستور را **پیش از** نصب `requirements.txt` بزن تا نسخهٔ CUDA نصب شود. [دستور رسمی PyTorch](https://pytorch.org/get-started/previous-versions/)

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

در دستورهای بعد، `python` باید پایتون همان محیط باشد. در PowerShell می‌توانی به‌جای `python` مسیر `.\.venv\Scripts\python.exe` را بنویسی. اگر روی Colab آموزش می‌دهی، پوشهٔ `hand_gestures`، فایل `requirements.txt` و پوشهٔ `dataset` را منتقل کن. فرمان‌ها را از ریشهٔ پروژه بزن و پوشهٔ `runs` را در پایان نگه دار.

## آماده‌سازی داده

مراحل ضبط، جدول ۱۵ ژست و کلیدهای برچسب‌زن در [راهنمای دیتاست](DATASET_GUIDE.md) آمده‌اند.

```powershell
python -m hand_gestures init-recordings
python -m hand_gestures classes
python -m hand_gestures extract
python -m hand_gestures annotate
python -m hand_gestures check-data
```

`check-data` پوشش کلاس‌ها، وجود و اعتبار فایل‌های لیبل و استقلال جلسه‌ها را بررسی می‌کند. تصویر یکسان در دو بخش خطا می‌دهد. بعد از کنترل موفق، `dataset/data.yaml`، فهرست تصاویر هر بخش و `dataset/summary.csv` به‌روزرسانی می‌شوند. هر فریم یک فایل متنی YOLO دارد. برای فریم تأییدشدهٔ بدون ژست هدف، فایل لیبل خالی است. [ساختار دیتاست YOLO](https://docs.ultralytics.com/datasets/detect/)

## آموزش و مقایسه

```powershell
python -m hand_gestures train --models n s m --epochs 30 --imgsz 416 --batch 16 --device 0
python -m hand_gestures evaluate --device 0
python -m hand_gestures export
```

- `n`، `s` و `m` به‌ترتیب Nano، Small و Medium هستند. `l` و `x` هم در کد پشتیبانی می‌شوند. بار اول وزن‌های اولیهٔ COCO دانلود می‌شوند. سپس هر نسخه روی دیتاست ژست دست Fine-tune می‌شود. آموزش سه نسخه با split، اندازهٔ ورودی، epoch، batch، seed و optimizer یکسان انجام می‌شود. برگرداندن تصویر غیرفعال است چون برچسب چپ و راست با flip عوض می‌شود. [مستند YOLO26](https://docs.ultralytics.com/models/yolo26/)
- اگر CUDA فعال است، `--device 0` از GPU اول استفاده می‌کند. اگر حافظه کم آمد، با یک بچ کوچک‌تر برای هر سه مدل و یک مسیر تازه مثل `--run runs/gestures-b8` اجرا کن. در فرمان‌های `evaluate`، `export` و `demo` هم همین مسیر را بده. برای اجرای CPU، `--device cpu` را به `train` و `evaluate` اضافه کن.
- با تکرار همان فرمان آموزش، نسخه‌های کامل رد می‌شوند و نسخهٔ دارای آخرین checkpoint قابل ادامه، ادامه پیدا می‌کند. پس از تغییر داده یا پارامتر، یک پوشهٔ `--run` تازه انتخاب کن تا نتایج قابل پیگیری باشند.
- ارزیابی مدل را با mAP50-95 مجموعهٔ Validation انتخاب می‌کند و عملکرد همهٔ مدل‌های آموزش‌دیده را جداگانه روی Test می‌نویسد. در صورت تساوی، تأخیر inference روی Validation ملاک بعدی است. [شیوهٔ ارزیابی Ultralytics](https://docs.ultralytics.com/modes/val/)

| خروجی | محتوا |
| --- | --- |
| `runs/gestures/train/<model>/` | تنظیمات، نمودار `results.png`، لاگ `results.csv` و وزن `weights/best.pt` |
| `runs/gestures/report/report.md` | گزارش مقایسهٔ مدل‌ها شامل دقت، سرعت، اندازه، تعداد داده و چپ و راست |
| `runs/gestures/report/comparison.csv` و `comparison.png` | جدول اعداد و نمودار مقایسه روی آزمون |
| `runs/gestures/evaluation/test/<model>/` | ماتریس خطا، نمودارهای PR و F1، تصویر نمونه و جدول هر کلاس، ژست و سمت دست |
| `runs/gestures/deploy/` | وزن ONNX مدل منتخب و اطلاعات مدل و اندازهٔ ورودی |

در گزارش، Precision و Recall مربوط به تشخیص کادردار همراه با کلاس هستند. mAP50 در IoU برابر ۰٫۵ محاسبه می‌شود و mAP50-95 میانگین چند آستانه از ۰٫۵ تا ۰٫۹۵ است. در `per_gesture.csv` و `per_side.csv` مقدار AP میانگین AP کلاس‌های عضو است و خطای سمت دست همچنان در آن حساب می‌شود. `side_confusion.csv` جداگانه نشان می‌دهد برای هر سمت واقعی چه خروجی آمده و چند نمونه از دست رفته است.

## اجرای دموی زنده

```powershell
python -m hand_gestures demo --source 0
python -m hand_gestures demo --source demo_input.mp4 --save demo_annotated.mp4
```

`Q` پنجره را می‌بندد. دموی پیش‌فرض ONNX مدل منتخب را با ONNX Runtime روی CPU اجرا می‌کند. برای مقایسهٔ اجرای GPU می‌توان `--weights` و `--device 0` را به کار برد. اگر مدل منتخب مثلاً Small بود، فرمان زیر را بزن.

```powershell
python -m hand_gestures demo --source 0 --weights runs/gestures/train/yolo26s/weights/best.pt --device 0
```

عدد روی ویدیو سرعت تقریبی پردازش فریم است و بعد از گرم‌شدن به‌روزرسانی می‌شود. آن را همراه با نام مدل، نوع وزن و دستگاه در ویدیوی ارائه بگو. ONNX پس از خروجی روی یک تصویر Validation بارگذاری و بررسی می‌شود. [مستند خروجی ONNX](https://docs.ultralytics.com/integrations/onnx/)

## ربط به درس

در `slides/DL8.pdf` صفحات ۲۵ تا ۲۸ ایدهٔ تشخیص شیء و مقایسهٔ مدل‌ها را نشان می‌دهند. صفحات ۳۰ و ۳۱ برای نمایش روند آموزش و پیش‌بینی و صفحات ۳۲ تا ۳۴ برای IoU، معیارهای تشخیص و مبادلهٔ سرعت و دقت در ارائه مناسب‌اند.
