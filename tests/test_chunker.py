from types import SimpleNamespace

from src.chunk.chunker import (
    _pack,
    flatten_pages,
    split_oversized,
    split_sentences,
)


# Fake token counter: 1 token per whitespace-separated word. Offline + deterministic.
def WORDS(s):
    return len(s.split())


def B(type, content, order):
    return SimpleNamespace(type=type, content=content, order=order)


def P(page_number, blocks):
    return SimpleNamespace(page_number=page_number, blocks=blocks)


def test_flatten_drops_noise_keeps_reading_order_and_page():
    page = P(157, [
        B("header", "§ 2", None),          # noise
        B("number", "157", None),          # noise
        B("text", "second", 2),
        B("text", "first", 1),             # out of order on purpose
    ])
    units = flatten_pages([page])
    assert [u.text for u in units] == ["first", "second"]
    assert all(u.page == 157 for u in units)
    assert [u.kind for u in units] == ["text", "text"]


def test_flatten_image_block_becomes_image_unit_with_refs():
    page = P(170, [
        B("text", "see figure", 1),
        B("figure", '<img src="imgs/img_in_image_box_1.jpg">', 2),
    ])
    units = flatten_pages([page])
    assert units[1].kind == "image"
    assert units[1].text == ""
    assert units[1].image_refs == ["imgs/img_in_image_box_1.jpg"]


def test_flatten_marks_atomic_and_heading_and_skips_empty():
    page = P(1, [
        B("header", "§ 2. Title", 1),      # heading (has order)
        B("formula", "y=f(x)", 2),
        B("text", "   ", 3),               # empty after strip -> skipped
    ])
    units = flatten_pages([page])
    assert [u.type for u in units] == ["header", "formula"]
    assert units[0].heading is True
    assert units[1].atomic is True


def test_split_sentences_basic():
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]
    assert split_sentences("  solo  ") == ["solo"]


def test_split_oversized_splits_only_big_nonatomic_text():
    # max=5 words. A 9-word block must split; a small one and an atomic one stay whole.
    big = SimpleNamespace(kind="text", text="a b c d e f g h i", page=1, order=1,
                          type="text", atomic=False, image_refs=[], heading=False)
    small = SimpleNamespace(kind="text", text="x y", page=1, order=2,
                            type="text", atomic=False, image_refs=[], heading=False)
    atom = SimpleNamespace(kind="text", text="z " * 20, page=1, order=3,
                           type="formula", atomic=True, image_refs=[], heading=False)
    out = split_oversized([big, small, atom], target=5, max_tokens=5, counter=WORDS)
    # big -> 2 pieces, small -> 1, atom -> 1 (untouched)
    assert len(out) == 4
    assert all(WORDS(u.text) <= 5 for u in out[:3])
    assert out[3].atomic and out[3].text == atom.text


# ---------------------------------------------------------------------------
# _pack tests (Task 6)
# ---------------------------------------------------------------------------

def U(text="", *, kind="text", page=1, order=1, type="text", atomic=False,
      image_refs=None, heading=False):
    return SimpleNamespace(kind=kind, text=text, page=page, order=order, type=type,
                           atomic=atomic, image_refs=image_refs or [], heading=heading)


def test_pack_groups_to_target_and_indexes():
    units = [U("a b c", order=1), U("d e f", order=2), U("g h i", order=3)]
    # target 6 words: first two (6) fill chunk 0, third starts chunk 1
    chunks = _pack(units, "bk", target=6, max_tokens=12, overlap=0, counter=WORDS)
    assert [c.chunk_index for c in chunks] == [0, 1]
    assert chunks[0].text == "a b c\n\nd e f"
    assert chunks[1].text == "g h i"
    assert chunks[0].token_count == 6


def test_pack_records_page_span_across_pages():
    units = [U("a b", page=5, order=1), U("c d", page=6, order=2)]
    chunks = _pack(units, "bk", target=10, max_tokens=20, overlap=0, counter=WORDS)
    assert chunks[0].page_start == 5 and chunks[0].page_end == 6
    assert chunks[0].order_start == 1 and chunks[0].order_end == 2
    assert chunks[0].block_types == ["text"]


def test_pack_never_splits_atomic_block():
    # atomic block of 8 words with target 5: it must stay whole in its own chunk.
    units = [U("t1 t2", order=1), U("f1 f2 f3 f4 f5 f6 f7 f8", order=2, type="formula", atomic=True)]
    chunks = _pack(units, "bk", target=5, max_tokens=5, overlap=0, counter=WORDS)
    # chunk 0 = text, chunk 1 = whole formula (oversized but intact)
    assert chunks[0].text == "t1 t2"
    assert chunks[1].text == "f1 f2 f3 f4 f5 f6 f7 f8"
    assert "formula" in chunks[1].block_types


def test_pack_overlap_carries_tail_sentences():
    units = [U("One. Two. Three.", order=1), U("Four five six seven.", order=2)]
    # target small so each unit is its own chunk; overlap=2 words -> carry "Three."
    chunks = _pack(units, "bk", target=3, max_tokens=20, overlap=2, counter=WORDS)
    assert chunks[0].text == "One. Two. Three."
    assert chunks[1].text.startswith("Three.")


def test_pack_no_overlap_across_atomic_boundary():
    units = [U("a b c", order=1, type="formula", atomic=True), U("d e f", order=2)]
    chunks = _pack(units, "bk", target=2, max_tokens=10, overlap=5, counter=WORDS)
    # chunk after the atomic one must NOT be prefixed with the formula's text
    assert chunks[1].text == "d e f"


def test_pack_image_unit_attaches_refs_no_text():
    units = [U("see fig", order=1), U(kind="image", text="", order=2, type="figure",
                                      image_refs=["imgs/a.jpg"])]
    chunks = _pack(units, "bk", target=10, max_tokens=20, overlap=0, counter=WORDS)
    assert len(chunks) == 1
    assert chunks[0].text == "see fig"
    assert chunks[0].image_refs == ["imgs/a.jpg"]
    assert chunks[0].page_end == 1


def test_pack_heading_sets_path_for_following_chunks():
    units = [U("§ 2 Title", order=1, type="header", heading=True),
             U("body one", order=2), U("body two", order=3)]
    chunks = _pack(units, "bk", target=2, max_tokens=20, overlap=0, counter=WORDS)
    # heading text is in chunk 0; later chunks carry it as heading_path
    assert chunks[-1].heading_path == ["§ 2 Title"]


def test_pack_empty_units_returns_empty():
    assert _pack([], "bk", target=10, max_tokens=20, overlap=0, counter=WORDS) == []


def test_pack_image_only_state_emits_nothing():
    # A pure image unit with no surrounding text must NOT produce an empty-text chunk.
    units = [U(kind="image", text="", order=1, type="figure", image_refs=["imgs/x.jpg"])]
    chunks = _pack(units, "bk", target=10, max_tokens=20, overlap=0, counter=WORDS)
    assert chunks == []
