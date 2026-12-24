FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

RUN useradd -m -u 1000 user
WORKDIR /app

# Install CPU-only PyTorch (much smaller and faster to build)
RUN pip install --no-cache-dir \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir \
    fastapi uvicorn python-multipart pillow tqdm

COPY --chown=user server.py ./
COPY --chown=user utils ./utils
COPY --chown=user static ./static
COPY --chown=user test_images ./test_images
COPY --chown=user experiment/experiment1/decoder_10.pth ./experiment/experiment1/decoder_10.pth

USER user
EXPOSE 7860

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
