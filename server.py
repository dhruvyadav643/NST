import io
import time
import urllib.request
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
import torch
from torchvision import transforms

from utils.models import Decoder, VGGEncoder
from utils.utils import adaptive_instance_normalization

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / 'static'
TEST_IMAGES_DIR = BASE_DIR / 'test_images'
VGG_PATH = BASE_DIR / 'vgg_normalised.pth'
VGG_URL = 'https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/vgg_normalised.pth'


def ensure_vgg_weights() -> Path:
    if not VGG_PATH.exists():
        print(f'Downloading vgg_normalised.pth from {VGG_URL}...')
        urllib.request.urlretrieve(VGG_URL, str(VGG_PATH))
        print('Download complete.')
    return VGG_PATH


def find_latest_decoder() -> Path:
    exp_dir = BASE_DIR / 'experiment'
    if exp_dir.exists():
        ckpts = sorted(exp_dir.rglob('decoder_*.pth'), key=lambda p: p.stat().st_mtime, reverse=True)
        if ckpts:
            return ckpts[0]
    return BASE_DIR / 'experiment' / 'experiment1' / 'decoder_10.pth'


app = FastAPI(title='StyleForge AI')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DECODER_PATH = find_latest_decoder()

ENCODER = VGGEncoder(str(ensure_vgg_weights())).to(DEVICE).eval()
DECODER = Decoder().to(DEVICE).eval()
DECODER.load_state_dict(torch.load(str(DECODER_PATH), map_location=DEVICE))


def image_to_tensor(image: Image.Image, size: int = 512) -> torch.Tensor:
    tfms = []
    if size > 0:
        tfms.append(transforms.Resize(size))
    tfms.append(transforms.ToTensor())
    return transforms.Compose(tfms)(image.convert('RGB')).unsqueeze(0)


def tensor_to_png_bytes(tensor: torch.Tensor) -> bytes:
    img = transforms.ToPILImage()(tensor.squeeze(0).detach().cpu().clamp(0, 1))
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


@app.get('/api/status')
def api_status():
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    return {
        'device': device_name,
        'decoder': DECODER_PATH.name,
    }


@app.post('/api/transfer')
async def transfer_style(
    content: UploadFile = File(...),
    style: UploadFile = File(...),
    alpha: float = Form(0.85),
    size: int = Form(512),
):
    try:
        content_bytes = await content.read()
        style_bytes = await style.read()
        content_img = Image.open(io.BytesIO(content_bytes)).convert('RGB')
        style_img = Image.open(io.BytesIO(style_bytes)).convert('RGB')
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f'Invalid image file: {exc}')

    alpha = max(0.0, min(1.0, float(alpha)))
    size = max(128, min(1024, int(size)))

    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    c_tensor = image_to_tensor(content_img, size).to(DEVICE)
    s_tensor = image_to_tensor(style_img, size).to(DEVICE)

    with torch.no_grad():
        c_feat = ENCODER(c_tensor, is_test=True)
        s_feat = ENCODER(s_tensor, is_test=True)
        t = adaptive_instance_normalization(c_feat, s_feat)
        t = alpha * t + (1.0 - alpha) * c_feat
        out_tensor = DECODER(t).clamp(0, 1)

    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    png_bytes = tensor_to_png_bytes(out_tensor)
    return Response(
        content=png_bytes,
        media_type='image/png',
        headers={
            'X-Inference-Ms': str(elapsed_ms),
            'X-Decoder-Name': DECODER_PATH.name,
        },
    )


if TEST_IMAGES_DIR.exists():
    app.mount('/test_images', StaticFiles(directory=str(TEST_IMAGES_DIR)), name='test_images')

app.mount('/static', StaticFiles(directory=str(STATIC_DIR)), name='static')


@app.get('/')
def serve_index():
    return FileResponse(str(STATIC_DIR / 'index.html'))
