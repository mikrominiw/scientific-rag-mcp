# notebooks/ingest_smoke.py
"""Manual smoke for client ingestion. Start the server first (separate
terminal, needs Qdrant up + SERVE_API_KEY set in .env; EMBED_SERVICE_ENABLED=true
with src.embed_service.app running is strongly recommended -- see design spec):
    uv run --no-sync python -m src.serve.app
then run this with a path to a small PDF:
    uv run --no-sync python notebooks/ingest_smoke.py path/to/small.pdf my_book_id
Uploads the PDF, polls GET /ingest/{job_id} until done/failed, prints progress."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import httpx  # noqa: E402

from src.serve.config import ServeConfig  # noqa: E402

cfg = ServeConfig.from_env_file()
BASE = f"http://{cfg.host}:{cfg.port}"
HEADERS = {"Authorization": f"Bearer {cfg.api_key}"}


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: python notebooks/ingest_smoke.py <path-to-pdf> <book_id>")
    pdf_path, book_id = sys.argv[1], sys.argv[2]

    with httpx.Client(timeout=60.0) as client:
        with open(pdf_path, "rb") as f:
            resp = client.post(f"{BASE}/ingest", headers=HEADERS,
                                files={"file": (Path(pdf_path).name, f, "application/pdf")},
                                data={"book_id": book_id})
        resp.raise_for_status()
        job_id = resp.json()["job_id"]
        print(f"job_id: {job_id}")

        while True:
            status = client.get(f"{BASE}/ingest/{job_id}", headers=HEADERS).json()
            print(status)
            if status["status"] in ("done", "failed"):
                break
            time.sleep(2)


if __name__ == "__main__":
    main()
