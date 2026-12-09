# FeedbackWizard backend — FastAPI + LangGraph, CPU-only PyTorch.
FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/cache/hf DOCTR_CACHE_DIR=/cache/doctr TORCH_HOME=/cache/torch

# libGL/glib: OpenCV (pulled in by docTR) needs them even without a display
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.lock.txt .
# CPU wheels first (the default PyPI torch is the multi-GB CUDA build), then the exact locked tree.
RUN pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.lock.txt

COPY app app
COPY data data
COPY scripts scripts

RUN useradd -u 1000 -m fw && mkdir -p /data/jobs /data/course /data/profile /cache /app/data/standards \
 && chown -R fw /data /cache /app/data
USER fw

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-keep-alive", "75"]
