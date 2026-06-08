from pathlib import Path

from src.parse.cache import Cache, book_id_from_path
from src.parse.schema import Block, Page


def test_book_id_from_path_normalizes():
    assert book_id_from_path(Path("data/V.A.Zorich-Kniga-I.pdf")) == "v_a_zorich_kniga_i"


def test_cache_roundtrip_and_paths(tmp_path):
    cache = Cache(root=tmp_path)
    page = Page("zorich_t1", 169, "md-text", [Block("text", "hi", 1, (0.0, 0.0, 1.0, 1.0))], "cloud")

    assert not cache.exists("zorich_t1", 169)
    cache.save(page)
    assert cache.exists("zorich_t1", 169)
    assert cache.load("zorich_t1", 169) == page

    assert (tmp_path / "zorich_t1" / "page_0169.json").exists()
    assert (tmp_path / "zorich_t1" / "page_0169.md").read_text(encoding="utf-8") == "md-text"


def test_imgs_dir_path(tmp_path):
    cache = Cache(root=tmp_path)
    assert cache.imgs_dir("zorich_t1") == tmp_path / "zorich_t1" / "imgs"


def test_multiple_pages_same_book_dont_collide(tmp_path):
    cache = Cache(root=tmp_path)
    cache.save(Page("b", 7, "p7", [], "cloud"))
    cache.save(Page("b", 169, "p169", [], "cloud"))

    assert cache.exists("b", 7) and cache.exists("b", 169)
    assert cache.load("b", 7).markdown == "p7"
    assert cache.load("b", 169).markdown == "p169"
    assert (tmp_path / "b" / "page_0007.md").exists()   # zero-padding
    assert (tmp_path / "b" / "page_0169.md").exists()
