import argparse
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms
from torchvision.utils import save_image

from utils.models import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization


def load_image(path, size=512):
    image = Image.open(path).convert('RGB')
    tfms = []
    if size > 0:
        tfms.append(transforms.Resize(size))
    tfms.append(transforms.ToTensor())
    return transforms.Compose(tfms)(image).unsqueeze(0)


def parse_arguments():
    parser = argparse.ArgumentParser(description='Arbitrary Neural Style Transfer (AdaIN) Inference')
    parser.add_argument('--content', type=str, required=True,
                        help='Path to content image')
    parser.add_argument('--style', type=str, required=True,
                        help='Path to style image')
    parser.add_argument('--vgg', type=str, default='vgg_normalised.pth',
                        help='Path to pre-trained VGG weights')
    parser.add_argument('--decoder', type=str, default='experiment/experiment1/decoder_10.pth',
                        help='Path to trained decoder weights')
    parser.add_argument('--output', type=str, default='output.png',
                        help='Path to save stylized output image')
    parser.add_argument('--alpha', type=float, default=1.0,
                        help='Style strength between 0.0 (content only) and 1.0 (full style)')
    parser.add_argument('--content_size', type=int, default=512,
                        help='Resize shorter side of content image (0 to keep original size)')
    parser.add_argument('--style_size', type=int, default=512,
                        help='Resize shorter side of style image (0 to keep original size)')
    return parser.parse_args()


def main():
    args = parse_arguments()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    encoder = VGGEncoder(args.vgg).to(device).eval()
    decoder = Decoder().to(device).eval()
    decoder.load_state_dict(torch.load(args.decoder, map_location=device))

    content = load_image(args.content, args.content_size).to(device)
    style = load_image(args.style, args.style_size).to(device)

    with torch.no_grad():
        c_feat = encoder(content, is_test=True)
        s_feat = encoder(style, is_test=True)
        t = adaptive_instance_normalization(c_feat, s_feat)
        t = args.alpha * t + (1.0 - args.alpha) * c_feat
        output = decoder(t).clamp(0, 1)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(output, output_path)
    print(f'Saved stylized image to {output_path}')


if __name__ == '__main__':
    main()
