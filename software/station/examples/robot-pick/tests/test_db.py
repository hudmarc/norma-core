"""Object DB v1: association, present/remembered/gone, queries."""
import numpy as np

from robot_pick.memory.db import ObjectDB
from robot_pick.perception.objects import ObjectObs


def obs(label, x, y, colour=None, score=0.8, top=0.03):
    return ObjectObs(label, score, (0, 0, 1, 1), np.array([x, y, top / 2]), top, (0.03, 0.03, top), 0.0,
                     (0.0, 200.0, 150.0), colour, 500)


def test_same_object_is_updated_not_duplicated():
    db = ObjectDB(":memory:")
    a = db.record([obs("strawberry", 0.12, 0.01, "red")], t=1.0)
    b = db.record([obs("strawberry", 0.13, 0.015, "red")], t=2.0)  # moved 1.1 cm
    assert a == b
    o = db.get(a[0])
    assert o["n_obs"] == 2 and abs(o["x"] - 0.13) < 1e-9 and o["status"] == "present"
    assert len(db.observations(a[0])) == 2


def test_far_away_or_other_colour_is_a_new_object():
    db = ObjectDB(":memory:")
    a = db.record([obs("strawberry", 0.12, 0.0, "red")], t=1.0)[0]
    b = db.record([obs("strawberry", 0.20, 0.0, "red")], t=2.0)[0]
    c = db.record([obs("strawberry", 0.12, 0.0, "green")], t=3.0)[0]
    assert len({a, b, c}) == 3


def test_two_in_one_round_do_not_merge():
    db = ObjectDB(":memory:")
    ids = db.record([obs("cube", 0.12, 0.0), obs("cube", 0.125, 0.0)], t=1.0)
    assert len(set(ids)) == 2


def test_status_out_of_view_is_remembered_in_view_twice_is_gone():
    db = ObjectDB(":memory:")
    oid = db.record([obs("cup", 0.12, 0.0)], t=1.0)[0]
    db.record([], t=2.0, should_see=lambda p: False)  # looked elsewhere
    assert db.get(oid)["status"] == "remembered" and db.get(oid)["misses"] == 0
    db.record([], t=3.0, should_see=lambda p: True)  # in view, not seen: once
    assert db.get(oid)["status"] == "remembered" and db.get(oid)["misses"] == 1
    db.record([], t=4.0, should_see=lambda p: True)  # twice
    o = db.get(oid)
    assert o["status"] == "gone" and o["last_checked_absent"] == 4.0
    assert db.list() == [] and len(db.list(include_gone=True)) == 1
    # seen again at the same spot: a new object (the gone one is not revived)
    assert db.record([obs("cup", 0.12, 0.0)], t=5.0)[0] != oid


def test_seen_again_resets_misses():
    db = ObjectDB(":memory:")
    oid = db.record([obs("cup", 0.12, 0.0)], t=1.0)[0]
    db.record([], t=2.0, should_see=lambda p: True)
    db.record([obs("cup", 0.121, 0.0)], t=3.0)
    o = db.get(oid)
    assert o["status"] == "present" and o["misses"] == 0


def test_find_by_noun_and_colour():
    db = ObjectDB(":memory:")
    red, green, cube = db.record([obs("strawberry", 0.12, 0.0, "red"), obs("strawberry", 0.2, 0.0, "green"),
                                  obs("cube", 0.15, 0.1, "red")], t=1.0)
    assert [o["id"] for o in db.find("Grab the red strawberry")] == [red]
    assert {o["id"] for o in db.find("strawberries")} == {red, green}
    assert {o["id"] for o in db.find("the red one")} == {red, cube}
    assert db.find("blue cup") == []
