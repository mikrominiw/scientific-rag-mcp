# notebooks/embed_service_smoke.py
"""Manual smoke for the embed/rerank microservice. Start the server first
(separate terminal):
    uv run --no-sync python -m src.embed_service.app
then run this:
    uv run --no-sync python notebooks/embed_service_smoke.py
Hits /healthz, /embed, /rerank directly (no Qdrant/answer() involved)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import httpx  # noqa: E402

from src.embed_service.config import EmbedServiceConfig  # noqa: E402

cfg = EmbedServiceConfig.from_env_file()
BASE = f"http://{cfg.host}:{cfg.port}"


def main() -> None:
    with httpx.Client(timeout=120.0) as client:
        print("healthz:", client.get(f"{BASE}/healthz").json())

        embed_resp = client.post(f"{BASE}/embed", json={
            "texts": ["теорема Больцано-Коши", "Bolzano-Cauchy theorem"],
            "is_query": True,
        })
        embeddings = embed_resp.json()["embeddings"]
        print(f"embed: {len(embeddings)} vectors, dense dim={len(embeddings[0]['dense'])}, "
              f"sparse nnz={len(embeddings[0]['sparse_indices'])}")

        rerank_resp = client.post(f"{BASE}/rerank", json={
            "query": "теорема о промежуточном значении непрерывной функции",
            "passages": [
                "Теорема Больцано-Коши: если функция непрерывна на отрезке...",
                "Рецепт борща: свёкла, капуста, картофель...",
            ],
        })
        print("rerank scores:", rerank_resp.json()["scores"])


if __name__ == "__main__":
    main()
