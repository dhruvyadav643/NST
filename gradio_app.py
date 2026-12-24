import urllib.request
from pathlib import Path

import gradio as gr
from PIL import Image
import torch
from torchvision import transforms

try:
    import spaces
    gpu_decorator = spaces.GPU(duration=30)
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


def image_to_tensor(image: Image.Image, size: int = 512) -> torch.Tensor:
    tfms = []
    if size > 0:
        tfms.append(transforms.Resize(size))
    tfms.append(transforms.ToTensor())
    return transforms.Compose(tfms)(image.convert('RGB')).unsqueeze(0)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    return transforms.ToPILImage()(tensor.squeeze(0).detach().cpu().clamp(0, 1))


# Load model weights on CPU at startup (ZeroGPU-safe)
ensure_vgg_weights()
ENCODER_STATE = VGGEncoder(str(VGG_PATH)).eval()
DECODER_STATE = Decoder().eval()
DECODER_STATE.load_state_dict(torch.load(str(DECODER_PATH), map_location='cpu'))


@gpu_decorator
def transfer_style(content_img, style_img, alpha):
    if content_img is None and style_img is None:
        raise gr.Error('Please upload both a Content and Style image.')
    if content_img is None:
        raise gr.Error('Please upload a Content image.')
    if style_img is None:
        raise gr.Error('Please upload a Style image.')

    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        encoder = ENCODER_STATE.to(device).eval()
        decoder = DECODER_STATE.to(device).eval()

        c_tensor = image_to_tensor(content_img, 512).to(device)
        s_tensor = image_to_tensor(style_img, 512).to(device)

        with torch.no_grad():
            c_feat = encoder(c_tensor, is_test=True)
            s_feat = encoder(s_tensor, is_test=True)
            t = adaptive_instance_normalization(c_feat, s_feat)
            t = float(alpha) * t + (1.0 - float(alpha)) * c_feat
            out_tensor = decoder(t).clamp(0, 1)

        return tensor_to_pil(out_tensor)
    except Exception as exc:
        raise gr.Error(f'{type(exc).__name__}: {exc}')


CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Orbitron:wght@700;800&display=swap');

body, .gradio-container {
    background:
        radial-gradient(circle at 18% 20%, rgba(76, 29, 149, 0.25), transparent 40%),
        radial-gradient(circle at 82% 18%, rgba(59, 130, 246, 0.16), transparent 36%),
        linear-gradient(160deg, #090c1a 0%, #101428 52%, #0c1020 100%) !important;
    font-family: 'Inter', sans-serif !important;
}

.sf-hero {
    text-align: center;
    padding: 1.5rem 0 1rem;
}

.sf-hero h1 {
    font-family: 'Orbitron', sans-serif !important;
    font-size: 2.4rem !important;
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
}

.sf-btn {
    background: linear-gradient(90deg, #7c3aed 0%, #a855f7 55%, #c084fc 100%) !important;
    border: none !important;
    border-radius: 999px !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    letter-spacing: 0.1em !important;
    box-shadow: 0 0 22px rgba(168, 85, 247, 0.5) !important;
    max-width: 280px !important;
    margin: 0.5rem auto !important;
}

footer {
    display: none !important;
}
"""

theme = gr.themes.Soft(
    primary_hue='purple',
    secondary_hue='violet',
    neutral_hue='slate',
)

with gr.Blocks(title='STYLEFORGE AI', css=CUSTOM_CSS, theme=theme) as demo:
    gr.HTML(
        """
        <div class="sf-hero">
            <h1>STYLEFORGE AI</h1>
            <p>Redefine Reality with AI-Powered Artistry</p>
        </div>
        """
    )

    with gr.Row():
        content_in = gr.Image(label='CONTENT SOURCE', type='pil')
        style_in = gr.Image(label='STYLE REFERENCE', type='pil')

    alpha_slider = gr.Slider(
        minimum=0.0,
        maximum=1.0,
        value=0.85,
        step=0.05,
        label='STYLE STRENGTH',
    )

    transfer_btn = gr.Button('TRANSFER STYLE', variant='primary', elem_classes=['sf-btn'])

    output_img = gr.Image(label='STYLIZED OUTPUT', type='pil')

    transfer_btn.click(
        fn=transfer_style,
        inputs=[content_in, style_in, alpha_slider],
        outputs=output_img,
    )

    if Path(CONTENT_SAMPLE).exists() and Path(STYLE_SAMPLE).exists():
        gr.Examples(
            examples=[[CONTENT_SAMPLE, STYLE_SAMPLE, 0.85]],
            inputs=[content_in, style_in, alpha_slider],
            outputs=output_img,
            fn=transfer_style,
            label='EXAMPLES',
        )

if __name__ == '__main__':
    demo.launch()
