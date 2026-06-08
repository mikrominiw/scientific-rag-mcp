import json

from src.chunk.schema import Chunk


def _sample() -> Chunk:
    return Chunk(
        book_id="zorich_t1",
        chunk_index=3,
        text="Теорема. $f(x)=x$",
        token_count=7,
        page_start=169,
        page_end=170,
        order_start=2,
        order_end=11,
        heading_path=["§ 2"],
        block_types=["text", "formula"],
        image_refs=["imgs/img_in_table_box_1.jpg"],
    )


def test_chunk_roundtrips_through_dict():
    c = _sample()
    assert Chunk.from_dict(c.to_dict()) == c


def test_to_dict_is_json_serializable():
    json.dumps(_sample().to_dict())  # must not raise


def test_defaults_for_list_fields():
    c = Chunk("b", 0, "x", 1, 1, 1, None, None)
    assert c.heading_path == [] and c.block_types == [] and c.image_refs == []
