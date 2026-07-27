# Dockerfile
FROM python:3.12-slim

# GPU access comes from the host via nvidia-container-toolkit (`docker run
# --gpus all` / compose's `deploy.resources.reservations.devices`), not from a
# CUDA base image: the torch/paddle GPU wheels pulled in below bundle their
# own CUDA runtime libraries as pip dependencies. This image only needs the
# host's driver to be visible through the container runtime at `docker run`
# time -- it is not a portable multi-GPU image. Runs fine on CPU too (just
# slower for embedding/reranking); GPU is optional, not required.

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /app

# Dependency layer cached separately from source so code-only changes don't
# re-trigger a full `uv sync`.
COPY pyproject.toml uv.lock ./
RUN uv sync --inexact --no-install-project

COPY . .
RUN uv sync --inexact

# paddlepaddle-gpu is a manual prerequisite: it's not in uv.lock because the
# right wheel is tied to a specific CUDA build matching the host driver, so
# it can't be pinned portably in a lockfile. This build targets CUDA 12.9;
# adjust the `-i` index URL to match your GPU/driver if different (or skip
# this step entirely to run the cloud-only parsing engine on CPU).
RUN uv pip install paddlepaddle-gpu==3.3.0 \
        -i https://www.paddlepaddle.org.cn/packages/stable/cu129/

EXPOSE 8080
CMD ["uv", "run", "--no-sync", "python", "-m", "src.serve.app"]
