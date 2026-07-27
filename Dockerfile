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

# paddlepaddle-gpu (the local PP-StructureV3 parsing engine's dependency) is
# deliberately NOT installed in this image: src.serve.app (this image's only
# entrypoint) never invokes the local engine -- background ingestion jobs
# (src/ingest/) always use engine="cloud" (see DECISIONS.md #9/#11 on why
# local parsing is kept off the serving/ingestion GPU path). It's also not in
# uv.lock at all -- the right wheel is tied to a specific CUDA build matching
# the host driver, so it can't be pinned portably in a lockfile, and pulling
# it from its origin (a mainland-China CDN) has been unreliable in CI. If you
# need PP-StructureV3 for local/offline parsing outside this image, install
# it manually: `uv pip install paddlepaddle-gpu==<version> -i <index-for-your-CUDA>`
# (see the official PaddlePaddle install matrix for the right index URL).

EXPOSE 8080
CMD ["uv", "run", "--no-sync", "python", "-m", "src.serve.app"]
