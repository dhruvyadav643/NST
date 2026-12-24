import urllib.request
from pathlib import Path

import gradio as gr
from PIL import Image
import torch
from torchvision import transforms

try:
    import spaces
    gpu_decorator = spaces.GPU
except ImportError:
    def gpu_decorator(fn):
        return fn

from utils.models import Decoder, VGGEncoder
from utils.utils import adaptive_instance_normalization

BASE_DIR = Path(__file__).resolve().parent
VGG_PATH = BASE_DIR / 'vgg_normalised.pth'
VGG_URL = 'https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/vgg_normalised.pth'
DECODER_PATH = BASE_DIR / 'experiment' / 'experiment1' / 'decoder_10.pth'

CONTENT_SAMPLE = str(BASE_DIR / 'test_images' / 'content_sample.jpg')
STYLE_SAMPLE = str(BASE_DIR / 'test_images' / 'style_sample.jpg')


def ensure_vgg_weights() -> Path:
    if not VGG_PATH.exists():
        print(f'Downloading vgg_normalised.pth from {VGG_URL}...')
        urllib.request.urlretrieve(VGG_URL, str(VGG_PATH))
        print('Download complete.')
    return VGG_PATH


# Keep models on CPU at import time (required for Hugging Face ZeroGPU)
ENCODER = VGGEncoder(str(ensure_vgg_weights())).eval()
DECODER = Decoder().eval()
DECODER.load_state_dict(torch.load(str(DECODER_PATH), map_location='cpu'))


def image_to_tensor(image: Image.Image, size: int = 512) -> torch.Tensor:
    tfms = []
    if size > 0:
        tfms.append(transforms.Resize(size))
    tfms.append(transforms.ToTensor())
    return transforms.Compose(tfms)(image.convert('RGB')).unsqueeze(0)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    return transforms.ToPILImage()(tensor.squeeze(0).detach().cpu().clamp(0, 1))


@gpu_decorator
def transfer_style(content_img, style_img, alpha):
    if content_img is None and style_img is None:
        raise gr.Error('Please upload content and style images')
    if content_img is None:
        raise gr.Error('Please upload content image')
    if style_img is None:
        raise gr.Error('Please upload style image')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ENCODER.to(device)
    DECODER.to(device)

    c_tensor = image_to_tensor(content_img, 512).to(device)
    s_tensor = image_to_tensor(style_img, 512).to(device)

    with torch.no_grad():
        c_feat = ENCODER(c_tensor, is_test=True)
        s_feat = ENCODER(s_tensor, is_test=True)
        t = adaptive_instance_normalization(c_feat, s_feat)
        t = float(alpha) * t + (1.0 - float(alpha)) * c_feat
        out_tensor = DECODER(t).clamp(0, 1)

    return tensor_to_pil(out_tensor)


CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Orbitron:wght@600;700;800&display=swap');

body, .gradio-container {
    background:
        radial-gradient(circle at 18% 20%, rgba(76, 29, 149, 0.25), transparent 40%),
        radial-gradient(circle at 82% 18%, rgba(59, 130, 246, 0.16), transparent 36%),
        radial-gradient(circle at 50% 85%, rgba(88, 28, 135, 0.2), transparent 45%),
        linear-gradient(160deg, #090c1a 0%, #101428 52%, #0c1020 100%) !important;
    font-family: 'Inter', sans-serif !important;
    color: #e2e8f0 !important;
    max-width: 860px !important;
    margin: 0 auto !important;
}

.sf-hero {
    text-align: center;
    padding: 1.5rem 0 1rem;
}

.sf-hero h1 {
    font-family: 'Orbitron', sans-serif !important;
    font-size: 2.5rem !important;
    font-weight: 800 !important;
    letter-spacing: 0.08em !important;
    margin: 0 !important;
    background: linear-gradient(90deg, #93c5fd 0%, #c084fc 52%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 0 22px rgba(192, 132, 252, 0.3));
}

.sf-hero p {
    margin-top: 0.4rem !important;
    color: #a5b4fc !important;
    font-size: 0.92rem !important;
    opacity: 0.88;
}

.sf-panel {
    background: rgba(24, 29, 49, 0.86) !important;
    border: 1px solid rgba(139, 149, 198, 0.18) !important;
    border-radius: 10px !important;
    box-shadow: 0 16px 36px rgba(0, 0, 0, 0.4) !important;
}

.sf-btn {
    background: linear-gradient(90deg, #7c3aed 0%, #a855f7 55%, #c084fc 100%) !important;
    border: none !important;
    border-radius: 999px !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    box-shadow: 0 0 22px rgba(168, 85, 247, 0.5) !important;
    padding: 0.7rem 1.8rem !important;
    max-width: 260px !important;
    margin: 0.5rem auto !important;
    display: block !important;
}

.sf-btn:hover {
    box-shadow: 0 0 32px rgba(192, 132, 252, 0.75) !important;
    transform: translateY(-1px);
}

input[type="range"] {
    accent-color: #c084fc !important;
}

footer {
    display: none !important;
}
"""

with gr.Blocks(title='STYLEFORGE AI', css=CUSTOM_CSS, theme=gr.themes.Base()) as demo:
    gr.HTML(
        """
        <div class="sf-hero">
            <h1>STYLEFORGE AI</h1>
            <p>Redefine Reality with AI-Powered Artistry</p>
        </div>
        """
    )

    with gr.Row():
        content_in = gr.Image(
            label='CONTENT SOURCE',
            type='pil',
            height=260,
            elem_classes=['sf-panel'],
        )
        style_in = gr.Image(
            label='STYLE REFERENCE',
            type='pil',
            height=260,
            elem_classes=['sf-panel'],
        )

    alpha_slider = gr.Slider(
        minimum=0.0,
        maximum=1.0,
        value=0.85,
        step=0.05,
        label='STYLE STRENGTH',
    )

    transfer_btn = gr.Button('TRANSFER STYLE', elem_classes=['sf-btn'])

    output_img = gr.Image(
        label='STYLIZED OUTPUT',
        type='pil',
        height=380,
        elem_classes=['sf-panel'],
    )

    transfer_btn.click(
        fn=transfer_style,
        inputs=[content_in, style_in, alpha_slider],
        outputs=output_img,
    )

    gr.Examples(
        examples=[[CONTENT_SAMPLE, STYLE_SAMPLE, 0.85]],
        inputs=[content_in, style_in, alpha_slider],
        outputs=output_img,
        fn=transfer_style,
        label='EXAMPLES',
    )

if __name__ == '__main__':
    demo.launch()
