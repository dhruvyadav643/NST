---
title: StyleForge AI
emoji: 🎨
colorFrom: purple
colorTo: pink
sdk: gradio
app_file: gradio_app.py
pinned: false
---

# StyleForge AI — Arbitrary Neural Style Transfer (AdaIN)

Real-time **Arbitrary Neural Style Transfer** built with PyTorch using **Adaptive Instance Normalization (AdaIN)** (Huang & Belongie, 2017), complete with a custom dark-mode **StyleForge AI** web UI powered by FastAPI.

![StyleForge AI Example](test_images/stylized_sample.png)

## Features
- **Arbitrary Style Transfer:** Transfer any style image onto any content photo in a single forward pass.
- **Adjustable Style Strength (`α`):** Smoothly interpolate between original content (`0.0`) and full stylization (`1.0`).
- **Fast GPU Training:** Optimized `train.py` with `bfloat16` mixed precision, multi-worker data loading, and cuDNN benchmarking (~3.5 min/epoch on RTX 4050).
- **StyleForge AI Web UI:** FastAPI backend + responsive starry-night frontend with drag-and-drop uploads, live inference timing, and PNG download.
- **Alternative Streamlit UI:** Included in `app.py`.

## Project Structure
```text
├── train.py                  # AdaIN decoder training script
├── test.py                   # CLI inference script
├── server.py                 # FastAPI backend for StyleForge AI UI
├── app.py                    # Alternative Streamlit UI
├── static/index.html         # StyleForge AI frontend
├── utils/
│   ├── models.py             # Frozen VGGEncoder & trainable Decoder
│   └── utils.py              # Dataset loader, transforms, AdaIN & mean/std ops
├── test_images/              # Sample content, style, and stylized images
└── experiment/experiment1/
    └── decoder_10.pth        # Trained decoder checkpoint (10 epochs)
```

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download pre-trained VGG weights:**
   Place `vgg_normalised.pth` (standard normalized VGG-19 weights used in AdaIN) in the project root.

## Usage

### Run the Web UI (StyleForge AI)
```bash
uvicorn server:app --host 127.0.0.1 --port 8000
```
Open **http://localhost:8000** in your browser.

### Run CLI Inference
```bash
python test.py \
  --content test_images/content_sample.jpg \
  --style test_images/style_sample.jpg \
  --output output.png \
  --alpha 0.85
```

### Train From Scratch
Download a content dataset (e.g. COCO `test2017`) and a style dataset (e.g. WikiArt), then run:
```bash
python train.py \
  --content_dir test2017 \
  --style_dir train_2 \
  --vgg vgg_normalised.pth \
  --epochs 10 \
  --batch_size 8 \
  --save_interval 2
```

## Model Details
- **Encoder:** Pre-trained VGG-19 up to `relu4_1` (frozen).
- **Style Alignment:** Parameter-free AdaIN aligning channel-wise mean and variance of content features to style features.
- **Decoder:** Symmetric convolutional decoder with reflection padding and nearest-neighbor upsampling.
- **Loss:** MSE content loss against the AdaIN target `t` + multi-layer mean & standard deviation style loss across `relu1_1` through `relu4_1`.
