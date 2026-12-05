"""Detector plumbing that needs no model download: query parsing, NMS, the colour backend, the
backend switch, and Grounding DINO's phrase -> prompt mapping."""
import cv2
import numpy as np
import pytest

from robot_pick.perception.detect import Box2D, make_detector, nms, split_query
from robot_pick.perception.detect.grounding_dino import _best_class


def test_split_query():
    assert split_query("Grab the red strawberry!") == ({"red"}, "strawberry")
    assert split_query("pick up the small green cube please") == ({"green"}, "small cube")
    assert split_query("the blue one") == ({"blue"}, "")


def test_nms_keeps_the_best_of_overlapping_boxes():
    a = Box2D("cube", 0.9, (0, 0, 100, 100))
    b = Box2D("block", 0.5, (5, 5, 100, 100))
    c = Box2D("cup", 0.4, (300, 300, 400, 400))
    assert nms([b, a, c]) == [a, c]


def test_backend_is_chosen_by_config():
    det = make_detector({"detect": {"backend": "colour", "colour": {"min_area_px": 100}}})
    assert det.name == "colour" and det.min_area == 100
    with pytest.raises(ValueError):
        make_detector({"detect": {"backend": "nope"}})


def test_colour_backend_finds_the_red_blob_for_a_red_query():
    img = np.full((300, 400, 3), 160, np.uint8)
    cv2.rectangle(img, (50, 60), (110, 120), (30, 30, 210), -1)  # red
    cv2.rectangle(img, (250, 150), (320, 220), (40, 180, 40), -1)  # green
    det = make_detector({"detect": {"backend": "colour", "colour": {"min_area_px": 500}}})
    red = det.detect(img, ["red strawberry"])
    assert len(red) == 1 and red[0].label == "red strawberry"
    x0, y0, x1, y1 = red[0].box
    assert abs(x0 - 50) <= 1 and abs(y1 - 121) <= 1
    both = det.detect(img, ["thing"])
    assert {b.phrase for b in both} == {"red", "green"}


def test_grounding_dino_phrases_map_back_to_prompts():
    classes = ["red strawberry", "cube", "cup"]
    assert _best_class("red strawberry", classes) == "red strawberry"
    assert _best_class("strawberry", classes) == "red strawberry"
    assert _best_class("cube cup", classes) in {"cube", "cup"}
    assert _best_class("table", classes) is None


def test_yolo_world_asks_coloured_prompts_and_reports_the_plain_one():
    from robot_pick.perception.detect.yolo_world import EXPAND_COLOURS, YoloWorld

    yw = YoloWorld.__new__(YoloWorld)  # no model needed for the class list
    yw.colour_prompts = True
    src = yw.classes_for(["red ball", "Ball", "cube"])
    assert list(src)[:3] == ["red ball", "ball", "cube"]  # explicit prompts first
    assert src["red ball"] == "red ball"  # asked for explicitly: reported as asked
    assert src["orange ball"] == "ball" and src["blue cube"] == "cube"
    assert "red red ball" not in src and len(src) == 3 + 2 * len(EXPAND_COLOURS) - 1
    yw.colour_prompts = False
    assert list(yw.classes_for(["ball"])) == ["ball"]


def test_canonical_label_drops_only_measured_colours():
    from robot_pick.perception.detect import canonical_label

    assert canonical_label("Red Ball") == "ball"
    assert canonical_label("white tube") == "white tube"  # white is not measured: keep it in the name
    assert canonical_label("red") == "red"
