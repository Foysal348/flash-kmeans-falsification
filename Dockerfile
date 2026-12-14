# Exact environment of run 4 (paper stack). Run with: docker run --gpus all -it <image>
FROM python:3.12.3-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128 \
 && pip install --no-cache-dir triton==3.3.1 numpy==2.5.5 pandas==2.2.3 \
 && pip install --no-cache-dir "flash-kmeans @ git+https://github.com/svg-project/flash-kmeans@b2c1c83b49301dda4807990d0a90ae4bf9cdd3b0"
WORKDIR /work
COPY falsify/ falsify/
CMD ["python", "falsify/bench_full.py", "--help"]
