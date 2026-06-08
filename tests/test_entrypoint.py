import pytest

from src.parse import make_parser
from src.parse.engines.cloud_vl import CloudVLParser
from src.parse.engines.structurev3 import StructureV3Parser
from src.parse.config import CloudConfig
from src.parse.cache import Cache


def test_make_parser_selects_engine(tmp_path):
    cache = Cache(root=tmp_path)
    cfg = CloudConfig(token="t")
    assert isinstance(make_parser("cloud", cache=cache, cloud_config=cfg), CloudVLParser)
    assert isinstance(make_parser("structurev3", cache=cache), StructureV3Parser)


def test_make_parser_unknown_engine_raises():
    with pytest.raises(ValueError, match="unknown engine"):
        make_parser("nope")
