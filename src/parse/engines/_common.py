from __future__ import annotations

from ..schema import Block


def blocks_from_parsing_res(
    parsing_res_list: list[dict],
    label_map: dict[str, str] | None = None,
) -> list[Block]:
    """Build canonical ``Block``s from an engine's ``parsing_res_list``.

    Shared by both engines so their block output cannot drift apart. The raw
    block dict shape is identical across engines (``block_label`` /
    ``block_content`` / ``block_order`` / ``block_bbox``). ``label_map`` (cloud
    only) remaps engine-specific labels to the canonical vocabulary; labels not
    in the map pass through unchanged.
    """
    blocks = []
    for b in parsing_res_list:
        x0, y0, x1, y1 = b["block_bbox"]  # exactly 4 coords expected
        label = b["block_label"]
        if label_map:
            label = label_map.get(label, label)
        blocks.append(
            Block(
                type=label,
                content=b.get("block_content", ""),
                order=b.get("block_order"),
                bbox=(float(x0), float(y0), float(x1), float(y1)),
            )
        )
    return blocks
