"""Manual end-to-end smoke: parse a few real pages via the parse() interface (cloud).

Запуск:  uv run python notebooks/parse_smoke.py
Это НЕ юнит-тест — единственная живая проверка собранного пакета against the real
cloud. Тратит ~3 страницы квоты. Повторный запуск мгновенный (кэш).
"""

import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.parse import parse  # noqa: E402

BOOK = ROOT / "data" / "V.A.Zorich-Kniga-I-10-izdanie-Corr.pdf"
PAGES = [168, 169, 170]  # 0-based: 3 страницы с текстом + формулами
OUT = ROOT / "output" / "smoke_3pages.pdf"

sys.stdout.reconfigure(encoding="utf-8")
OUT.parent.mkdir(parents=True, exist_ok=True)

# режем мини-PDF из 3 страниц, чтобы smoke стоил ~3 страницы квоты
with pymupdf.open(BOOK) as src, pymupdf.open() as sub:
    for p in PAGES:
        sub.insert_pdf(src, from_page=p, to_page=p)
    sub.save(OUT)

pages = parse(OUT, engine="cloud")

print(f"\nстраниц распарсено: {len(pages)}")
if not pages:
    sys.exit("Ничего не распарсилось (см. лог выше — вероятно сетевой сбой облака). "
             "Кэш не записан, повторный запуск дотянет недостающие страницы.")
for pg in pages:
    print(f"  стр {pg.page_number}: {len(pg.blocks)} блоков, движок={pg.engine}")
print("\n--- markdown первой страницы (голова) ---")
print(pages[0].markdown[:400])
print(f"\nкэш: data/parsed/{OUT.stem}/  (повторный запуск — мгновенный)")
