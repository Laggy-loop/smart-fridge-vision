"""Run: python3 test_tracker.py  (no dependencies)"""
from tracker import Detection, LineCounter


def walk(counter, cls, xs, y=100):
    for x in xs:
        counter.update([Detection(cls, x, y)])


def test_take_out():
    c = LineCounter(line_x=320)
    walk(c, "pepsi", [200, 260, 310, 350, 420])
    assert c.net() == {"pepsi": 1}


def test_take_and_put_back():
    c = LineCounter(line_x=320)
    walk(c, "fanta", [250, 310, 360, 400, 350, 300, 240])
    assert c.net() == {"fanta": 0}
    assert c.taken["fanta"] == 1 and c.returned["fanta"] == 1


def test_same_item_taken_twice():
    c = LineCounter(line_x=320)
    walk(c, "sprite", [300, 340, 300, 340])
    assert c.net() == {"sprite": 1}
    assert c.taken["sprite"] == 2


def test_never_crosses():
    c = LineCounter(line_x=320)
    walk(c, "coca-cola", [100, 150, 200, 250, 300])
    assert c.net() == {}


def test_two_items_opposite_directions():
    c = LineCounter(line_x=320)
    for a, b in [(280, 360), (310, 330), (340, 300), (380, 260)]:
        c.update([Detection("pepsi", a, 100), Detection("fanta", b, 300)])
    assert c.net() == {"fanta": -1, "pepsi": 1}


def test_classes_do_not_swap():
    # two different products close together: each keeps its own track
    c = LineCounter(line_x=320)
    for x in [300, 315, 330, 345]:
        c.update([Detection("pepsi", x, 100), Detection("sprite", 300, 110)])
    assert c.net() == {"pepsi": 1}


def test_jump_too_far_is_new_item():
    c = LineCounter(line_x=320, max_dist=120)
    walk(c, "pepsi", [100, 500])   # 400 px jump: not the same item
    assert c.net() == {}


def test_survives_missed_frames():
    c = LineCounter(line_x=320, max_missed=5)
    c.update([Detection("pepsi", 290, 100)])
    c.update([])            # occluded by a hand
    c.update([])
    c.update([Detection("pepsi", 350, 100)])
    assert c.net() == {"pepsi": 1}


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"All {len(tests)} tests passed.")
