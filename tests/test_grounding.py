from sgv.grounding import inside, parse_point, smart_resize, to_original, xywh_to_xyxy, MIN_TOKENS, MAX_TOKENS, FACTOR

MINP, MAXP = MIN_TOKENS * FACTOR * FACTOR, MAX_TOKENS * FACTOR * FACTOR


def test_smart_resize_caps_tokens():
    h, w = smart_resize(1440, 2560)
    assert h % 28 == 0 and w % 28 == 0 and h * w <= MAXP


def test_parse_point_formats():
    assert parse_point("[123, 45]") == (123.0, 45.0)
    assert parse_point('{"bbox_2d": [10, 20, 30, 40]}') == (20.0, 30.0)
    assert parse_point("click at (5.5, 6)") == (5.5, 6.0)
    assert parse_point("no idea") is None


def test_to_original_scales_back():
    h, w = smart_resize(1440, 2560)
    x, y = to_original((w / 2, h / 2), 2560, 1440, MINP, MAXP)
    assert abs(x - 1280) < 1 and abs(y - 720) < 1


def test_inside_edges():
    assert inside((10, 10), [10, 10, 20, 20]) and not inside((21, 10), [10, 10, 20, 20])
    assert xywh_to_xyxy([1, 2, 3, 4]) == [1, 2, 4, 6]
