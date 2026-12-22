# Stage 1: builder
FROM python:3.14-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.5.30 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Two-pass sync for better layer caching:
# Pass 1: install dependencies only (cached unless pyproject.toml/uv.lock changes)
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

# Pass 2: install the project itself
COPY README.md ./
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

# Extra CUDA libs the wheels don't otherwise pull (x86_64 only; arm64 is CPU-only):
#   - CTranslate2 dlopens libcublas.so.12 / libcudnn.so.9 (CUDA 12).
#   - torchcodec (torchaudio's decode backend) NEEDs CUDA-13 NPP (libnppicc.so.13 et al.),
#     which is not a torch dependency, so it must be installed explicitly. Use the unsuffixed
#     `nvidia-npp` wheel — it's the CUDA-13 build (matching torch's unsuffixed nvidia-* cu13
#     deps); the `nvidia-npp-cu13` name is a deprecated stub that fails to build.
#   - onnxruntime-gpu replaces plain `onnxruntime` (a transitive dep of kokoro-onnx, CPU-only)
#     so ONNX Runtime's default session picks up CUDAExecutionProvider automatically — see
#     tts.py. Both wheels install into the same `onnxruntime/` import path; installing this
#     second and `--no-deps` overwrites those files in place rather than leaving two conflicting
#     packages registered, same trick as the CTranslate2/torchcodec libs above.
#     onnxruntime-gpu >= 1.28 is a CUDA 13 build and dlopens libcurand.so.10, which no other
#     wheel here pulls in. Missing it makes the CUDA provider fall back to CPU silently, so every
#     version below is pinned and the ldd guard after ldconfig fails the build on a gap.
#     Renovate bumps the ARG lines (renovate.json). Move these together when the CUDA major moves.
ARG ORT_GPU_VERSION=1.32.0
ARG NVIDIA_CURAND_VERSION=10.4.5.76
ARG NVIDIA_CUBLAS_CU12_VERSION=12.9.3.13
ARG NVIDIA_CUDNN_CU12_VERSION=9.29.0.40
ARG NVIDIA_NPP_VERSION=13.3.0.6
RUN if [ "$(uname -m)" = "x86_64" ]; then \
    uv pip install --python /app/.venv/bin/python --no-deps \
        "nvidia-cublas-cu12==${NVIDIA_CUBLAS_CU12_VERSION}" \
        "nvidia-cudnn-cu12==${NVIDIA_CUDNN_CU12_VERSION}" \
        "nvidia-npp==${NVIDIA_NPP_VERSION}" \
        "nvidia-curand==${NVIDIA_CURAND_VERSION}" \
        "onnxruntime-gpu==${ORT_GPU_VERSION}"; fi


# Stage 2: final runtime image
FROM python:3.14-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system appuser && useradd --system --gid appuser appuser
RUN mkdir -p /home/appuser && chown appuser:appuser /home/appuser

COPY --from=builder /app/.venv /app/.venv

# Put every CUDA lib that ships inside the copied venv onto the system loader path. torch loads
# its own libs via RUNPATH, but standalone extensions resolve NEEDED libs through the system
# search path — without this, torchcodec can't find libnppicc.so.13 and CTranslate2 can't find
# libcublas.so.12 (the builder-stage ld.so.conf does not survive the COPY above). One ldconfig
# covers cublas/cudnn (CTranslate2), npp (torchcodec), and torch's cu13 runtime libs.
RUN find /app/.venv -type d -path '*/nvidia/*/lib' > /etc/ld.so.conf.d/nvidia-venv.conf && ldconfig

# Fail the build if the ONNX Runtime CUDA provider can't resolve a library. The host driver
# (libcuda, libnvidia-*) is bind-mounted at runtime and is absent here, so it is excluded.
RUN if [ "$(uname -m)" = "x86_64" ]; then \
    ! ldd "$(find /app/.venv -name libonnxruntime_providers_cuda.so)" | grep 'not found' \
      | grep -v -E 'libcuda\.so|libnvidia-'; fi

RUN mkdir /app/models && chown appuser:appuser /app/models

ENV PATH="/app/.venv/bin:$PATH"
ENV HOME=/home/appuser

USER appuser

EXPOSE 8000

# Default to the model-owner OpenAI server. Run the WebDAV poll loop instead by overriding
# the command to `whisperwebdav` (see docker-compose.yaml for both services).
CMD ["whisperwebdav-server"]
