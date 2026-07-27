from types import SimpleNamespace

from src.chunk.classify import (
    extract_image_paths,
    is_atomic,
    is_heading,
    is_image,
    is_noise,
)


def B(type, content="", order=1):
    return SimpleNamespace(type=type, content=content, order=order)


def test_running_header_and_page_number_are_noise():
    assert is_noise(B("header", "§ 2", order=None))
    assert is_noise(B("number", "157", order=None))


def test_header_with_reading_order_is_not_noise_but_is_heading():
    h = B("header", "§ 2. Свойства", order=4)
    assert not is_noise(h)
    assert is_heading(h)


def test_text_and_formula_are_not_noise_not_image():
    for t in ("text", "formula", "table", "figure_title"):
        b = B(t)
        assert not is_noise(b) and not is_image(b)


def test_image_types():
    for t in ("chart", "figure", "image"):
        assert is_image(B(t))
    assert not is_image(B("text"))


def test_atomic_types():
    assert is_atomic(B("formula")) and is_atomic(B("table"))
    assert not is_atomic(B("text")) and not is_atomic(B("figure_title"))


def test_extract_image_paths_from_img_tag_and_markdown():
    html = '<img src="imgs/img_in_image_box_1.jpg" alt="x">'
    md = '![fig](imgs/img_in_chart_box_2.png)'
    assert extract_image_paths(html) == ["imgs/img_in_image_box_1.jpg"]
    assert extract_image_paths(md) == ["imgs/img_in_chart_box_2.png"]
    assert extract_image_paths("no images here") == []
    assert extract_image_paths("") == []
