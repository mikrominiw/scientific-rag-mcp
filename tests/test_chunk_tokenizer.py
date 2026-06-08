from src.chunk.tokenizer import default_token_counter, BGEM3TokenCounter


def test_default_returns_callable_without_loading_model():
    # Constructing must NOT download/load the tokenizer (lazy).
    counter = default_token_counter()
    assert callable(counter)
    assert counter._tok is None  # not loaded until first call


def test_fake_counter_is_just_a_callable():
    fake = lambda s: len(s.split())
    assert fake("a b c") == 3
