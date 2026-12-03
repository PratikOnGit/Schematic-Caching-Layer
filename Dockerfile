# Python 3.12 so redisvl 0.4.1 permits numpy 2 (on <3.12 it pins numpy<2).
FROM python:3.12-slim

# Keep Python output unbuffered and skip .pyc files.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models

WORKDIR /app

# Install CPU-only PyTorch first from the dedicated index. This avoids pulling
# the multi-gigabyte CUDA build that sentence-transformers would otherwise drag
# in, keeping the image lean and the build fast.
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8080

# Default command runs the proxy API (added in Phase 2). Verification scripts are
# run with `docker compose run --rm app python scripts/...`.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
