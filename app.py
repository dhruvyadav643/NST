import io
import time
import urllib.request
from pathlib import Path

from PIL import Image
import streamlit as st
import torch
from torchvision import transforms

from utils.models import Decoder, VGGEncoder
from utils.utils import adaptive_instance_normalization

st.set_page_config(
    page_title='Artisan AdaIN — Neural Style Transfer Studio',
    page_icon='🎨',
    layout='wide',
    initial_sidebar_state='expanded',
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: radial-gradient(circle at 12% 10%, rgba(99, 102, 241, 0.10), transparent 38%),
                radial-gradient(circle at 88% 8%, rgba(236, 72, 153, 0.08), transparent 35%),
                #0b0f19;
    color: #e5e7eb;
}

#MainMenu, footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1320px;
}

section[data-testid="stSidebar"] {
    background: #0f1524;
    border-right: 1px solid rgba(255, 255, 255, 0.07);
}

.hero-wrap {
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.5rem;
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(22, 30, 49, 0.92), rgba(15, 21, 36, 0.95));
    border: 1px solid rgba(255, 255, 255, 0.08);
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
}

.hero-title {
    margin: 0;
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    background: linear-gradient(90deg, #f8fafc 0%, #c4b5fd 55%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    margin: 0.35rem 0 0 0;
    font-size: 0.95rem;
    color: #94a3b8;
}

.badge-row {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
}

.status-badge {
    padding: 0.38rem 0.78rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    background: rgba(99, 102, 241, 0.14);
    color: #c7d2fe;
    border: 1px solid rgba(129, 140, 248, 0.28);
}

.status-badge.gpu {
    background: rgba(16, 185, 129, 0.14);
    color: #6ee7b7;
    border: 1px solid rgba(52, 211, 153, 0.28);
}

.studio-card {
    background: rgba(19, 26, 42, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 1.1rem 1.2rem 0.8rem 1.2rem;
    margin-bottom: 0.75rem;
}

.card-label {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #a5b4fc;
    margin-bottom: 0.25rem;
}

.card-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 0.65rem;
}

.meta-pill {
    display: inline-block;
    margin-top: 0.45rem;
    padding: 0.22rem 0.6rem;
    border-radius: 8px;
    font-size: 0.75rem;
    color: #cbd5e1;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.08);
}

.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.75rem 0 1.1rem 0;
}

.metric-box {
    background: rgba(19, 26, 42, 0.9);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 0.75rem 0.95rem;
}

.metric-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
}

.metric-value {
    font-size: 1.05rem;
    font-weight: 700;
    color: #f8fafc;
    margin-top: 0.18rem;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.65rem 1.4rem;
    font-weight: 700;
    font-size: 0.98rem;
    letter-spacing: 0.01em;
    box-shadow: 0 10px 28px rgba(99, 102, 241, 0.35);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

div.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 14px 34px rgba(139, 92, 246, 0.45);
}

div.stDownloadButton > button {
    background: rgba(16, 185, 129, 0.16);
    color: #6ee7b7;
    border: 1px solid rgba(52, 211, 153, 0.38);
    border-radius: 10px;
    font-weight: 600;
    width: 100%;
}

div.stDownloadButton > button:hover {
    background: rgba(16, 185, 129, 0.26);
    color: #d1fae5;
}

.sidebar-section {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #818cf8;
    margin: 0.75rem 0 0.35rem 0;
}

div[data-testid="stFileUploader"] {
    border-radius: 12px;
}

@media (max-width: 900px) {
    .metric-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
</style>
"""


def find_checkpoints():
    exp_dir = Path('experiment')
    if not exp_dir.exists():
        return []
    ckpts = sorted(exp_dir.rglob('decoder_*.pth'), key=lambda p: p.stat().st_mtime, reverse=True)
    return [str(p) for p in ckpts]


def find_samples():
    content_sample = Path('test_images/content_sample.jpg')
    style_sample = Path('test_images/style_sample.jpg')
    return (
        str(content_sample) if content_sample.exists() else None,
        str(style_sample) if style_sample.exists() else None,
    )


VGG_URL = 'https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/vgg_normalised.pth'


def ensure_vgg_weights(vgg_path: str) -> str:
    path = Path(vgg_path)
    if not path.exists() or path.stat().st_size < 10_000_000:
        with st.spinner('Downloading pre-trained VGG-19 weights (one-time setup)...'):
            urllib.request.urlretrieve(VGG_URL, str(path))
    return str(path)


@st.cache_resource(show_spinner='Initializing neural networks...')
def load_models(vgg_path: str, decoder_path: str):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    resolved_vgg = ensure_vgg_weights(vgg_path)
    encoder = VGGEncoder(resolved_vgg).to(device).eval()
    decoder = Decoder().to(device).eval()
    decoder.load_state_dict(torch.load(decoder_path, map_location=device, weights_only=False))
    return encoder, decoder, device


def image_to_tensor(image: Image.Image, size: int) -> torch.Tensor:
    tfms = []
    if size > 0:
        tfms.append(transforms.Resize(size))
    tfms.append(transforms.ToTensor())
    return transforms.Compose(tfms)(image.convert('RGB')).unsqueeze(0)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    tensor = tensor.squeeze(0).detach().cpu().clamp(0, 1)
    return transforms.ToPILImage()(tensor)


def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if 'history' not in st.session_state:
        st.session_state.history = []
    if 'use_samples' not in st.session_state:
        st.session_state.use_samples = False
    if 'alpha' not in st.session_state:
        st.session_state.alpha = 0.80

    has_cuda = torch.cuda.is_available()
    device_badge = (
        f'⚡ {torch.cuda.get_device_name(0).replace(" Laptop GPU", "")}'
        if has_cuda
        else 'CPU Mode'
    )

    checkpoints = find_checkpoints()
    active_ckpt_name = Path(checkpoints[0]).name if checkpoints else 'No checkpoint found'

    # Hero Header
    st.markdown(
        f"""
        <div class="hero-wrap">
            <div>
                <h1 class="hero-title">Artisan AdaIN Studio</h1>
                <p class="hero-sub">Real-time Arbitrary Neural Style Transfer — blend any content photo with any artistic style.</p>
            </div>
            <div class="badge-row">
                <span class="status-badge gpu">{device_badge}</span>
                <span class="status-badge">Model: {active_ckpt_name}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Controls
    with st.sidebar:
        st.markdown('<div class="sidebar-section">Model Configuration</div>', unsafe_allow_html=True)
        vgg_path = st.text_input('VGG Encoder Weights', value='vgg_normalised.pth')

        if checkpoints:
            decoder_path = st.selectbox(
                'Decoder Checkpoint',
                options=checkpoints,
                index=0,
                format_func=lambda p: Path(p).name,
            )
        else:
            decoder_path = st.text_input(
                'Decoder Checkpoint Path',
                value='experiment/experiment1/decoder_10.pth',
            )

        st.markdown('<div class="sidebar-section">Style Intensity</div>', unsafe_allow_html=True)
        preset_cols = st.columns(4)
        presets = [('Soft', 0.40), ('Bal.', 0.70), ('Vivid', 0.90), ('Max', 1.00)]
        for col, (label, val) in zip(preset_cols, presets):
            if col.button(label, use_container_width=True, key=f'preset_{label}'):
                st.session_state.alpha = val

        alpha = st.slider(
            'Alpha (style strength)',
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state.alpha),
            step=0.05,
            help='0.0 = original content only, 1.0 = full style transfer.',
        )
        st.session_state.alpha = alpha

        st.markdown('<div class="sidebar-section">Resolution</div>', unsafe_allow_html=True)
        content_size = st.slider('Content size (shorter side)', 256, 1024, 512, step=64)
        style_size = st.slider('Style size (shorter side)', 256, 1024, 512, step=64)

        sample_c, sample_s = find_samples()
        if sample_c and sample_s:
            st.markdown('<div class="sidebar-section">Quick Test</div>', unsafe_allow_html=True)
            if st.button('Load Sample Pair', use_container_width=True):
                st.session_state.use_samples = True

        st.markdown('<div class="sidebar-section">Pipeline</div>', unsafe_allow_html=True)
        st.caption(
            'VGGEncoder (relu4_1, frozen) → AdaIN statistical alignment → '
            'α-blending → Learned Decoder inversion.'
        )

    # Input Studio Columns
    col1, col2 = st.columns(2, gap='large')

    with col1:
        st.markdown(
            '<div class="studio-card">'
            '<div class="card-label">Step 01</div>'
            '<div class="card-title">Content Image</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        content_file = st.file_uploader(
            'Drop or browse content image',
            type=['jpg', 'jpeg', 'png', 'webp'],
            key='content',
            label_visibility='collapsed',
        )
        content_img = None
        if content_file is not None:
            content_img = Image.open(content_file).convert('RGB')
            st.session_state.use_samples = False
        elif st.session_state.use_samples and sample_c:
            content_img = Image.open(sample_c).convert('RGB')

        if content_img is not None:
            st.image(content_img, use_container_width=True)
            st.markdown(
                f'<span class="meta-pill">Dimensions: {content_img.width} × {content_img.height} px</span>',
                unsafe_allow_html=True,
            )

    with col2:
        st.markdown(
            '<div class="studio-card">'
            '<div class="card-label">Step 02</div>'
            '<div class="card-title">Style Reference</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        style_file = st.file_uploader(
            'Drop or browse style image',
            type=['jpg', 'jpeg', 'png', 'webp'],
            key='style',
            label_visibility='collapsed',
        )
        style_img = None
        if style_file is not None:
            style_img = Image.open(style_file).convert('RGB')
            st.session_state.use_samples = False
        elif st.session_state.use_samples and sample_s:
            style_img = Image.open(sample_s).convert('RGB')

        if style_img is not None:
            st.image(style_img, use_container_width=True)
            st.markdown(
                f'<span class="meta-pill">Dimensions: {style_img.width} × {style_img.height} px</span>',
                unsafe_allow_html=True,
            )

    st.write('')

    # Action Bar
    btn_l, btn_c, btn_r = st.columns([1.2, 1.6, 1.2])
    with btn_c:
        run_btn = st.button(
            '✨  Generate Stylized Artwork',
            type='primary',
            use_container_width=True,
            disabled=(content_img is None or style_img is None),
        )

    if run_btn and content_img is not None and style_img is not None:
        if not Path(decoder_path).exists():
            st.error(f'Decoder checkpoint not found: `{decoder_path}`')
            return

        encoder, decoder, device = load_models(vgg_path, decoder_path)

        with st.spinner('Transferring style in deep feature space...'):
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            content_tensor = image_to_tensor(content_img, content_size).to(device)
            style_tensor = image_to_tensor(style_img, style_size).to(device)

            with torch.no_grad():
                c_feat = encoder(content_tensor, is_test=True)
                s_feat = encoder(style_tensor, is_test=True)
                t = adaptive_instance_normalization(c_feat, s_feat)
                t = alpha * t + (1.0 - alpha) * c_feat
                out_tensor = decoder(t).clamp(0, 1)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000

            result_img = tensor_to_pil(out_tensor)

        st.session_state.latest_result = {
            'result': result_img,
            'content': content_img,
            'style': style_img,
            'alpha': alpha,
            'elapsed_ms': elapsed_ms,
            'checkpoint': Path(decoder_path).name,
            'output_size': f'{result_img.width} × {result_img.height}',
        }
        st.session_state.history.insert(0, st.session_state.latest_result)
        st.session_state.history = st.session_state.history[:6]

    # Output Display
    if 'latest_result' in st.session_state:
        res = st.session_state.latest_result
        st.divider()
        st.markdown(
            '<div class="card-label">Step 03</div>'
            '<div class="card-title">Stylized Output</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="metric-grid">
                <div class="metric-box">
                    <div class="metric-label">Inference Time</div>
                    <div class="metric-value">{res["elapsed_ms"]:.0f} ms</div>
                </div>
                <div class="metric-box">
                    <div class="metric-label">Output Resolution</div>
                    <div class="metric-value">{res["output_size"]}</div>
                </div>
                <div class="metric-box">
                    <div class="metric-label">Style Strength (α)</div>
                    <div class="metric-value">{res["alpha"]:.2f}</div>
                </div>
                <div class="metric-box">
                    <div class="metric-label">Checkpoint</div>
                    <div class="metric-value">{res["checkpoint"]}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tab_res, tab_compare, tab_trio = st.tabs(['Stylized Result', 'Before / After', 'Full Trio'])

        with tab_res:
            st.image(res['result'], use_container_width=True)

        with tab_compare:
            ca, cb = st.columns(2, gap='medium')
            with ca:
                st.caption('Original Content')
                st.image(res['content'], use_container_width=True)
            with cb:
                st.caption(f'Stylized (α = {res["alpha"]:.2f})')
                st.image(res['result'], use_container_width=True)

        with tab_trio:
            t1, t2, t3 = st.columns(3, gap='small')
            with t1:
                st.caption('Content')
                st.image(res['content'], use_container_width=True)
            with t2:
                st.caption('Style Reference')
                st.image(res['style'], use_container_width=True)
            with t3:
                st.caption('Stylized Output')
                st.image(res['result'], use_container_width=True)

        dl_l, dl_c, dl_r = st.columns([1.2, 1.6, 1.2])
        with dl_c:
            st.download_button(
                label='⬇  Download High-Res PNG',
                data=pil_to_png_bytes(res['result']),
                file_name=f'stylized_alpha_{res["alpha"]:.2f}.png',
                mime='image/png',
                use_container_width=True,
            )

    # Recent Session Gallery
    if len(st.session_state.history) > 1:
        st.divider()
        st.markdown(
            '<div class="card-label">Session History</div>'
            '<div class="card-title">Recent Generations</div>',
            unsafe_allow_html=True,
        )
        hist_cols = st.columns(min(len(st.session_state.history), 3), gap='medium')
        for idx, item in enumerate(st.session_state.history[:6]):
            with hist_cols[idx % 3]:
                st.image(item['result'], use_container_width=True)
                st.caption(f'α={item["alpha"]:.2f} · {item["output_size"]} · {item["elapsed_ms"]:.0f} ms')


if __name__ == '__main__':
    main()
