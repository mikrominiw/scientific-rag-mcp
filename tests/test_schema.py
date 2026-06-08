from src.parse.schema import Block, Page


def _sample_page() -> Page:
    return Page(
        book_id="zorich_t1",
        page_number=169,
        markdown="# x\n\n$$y=f(x)$$",
        blocks=[
            Block(type="formula", content="y=f(x)", order=2, bbox=(1.0, 2.0, 3.0, 4.0)),
            Block(type="number", content="169", order=None, bbox=(5.0, 6.0, 7.0, 8.0)),
        ],
        engine="cloud",
    )


def test_page_roundtrips_through_dict():
    page = _sample_page()
    restored = Page.from_dict(page.to_dict())
    assert restored == page
    # bbox must survive as a tuple (json would make it a list)
    assert isinstance(restored.blocks[0].bbox, tuple)


def test_to_dict_is_json_serializable():
    import json
    json.dumps(_sample_page().to_dict())  # must not raise
