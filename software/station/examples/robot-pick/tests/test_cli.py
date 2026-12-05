"""The CLI parses every P3 command (no hardware: argument parsing only)."""
import pytest

from robot_pick.app import cli


@pytest.mark.parametrize("argv", [
    ["observe", "--help"], ["objects", "--help"], ["touch", "--help"], ["touch-test", "--help"], ["self-mask", "--help"],
])
def test_help(argv, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 0
    assert "usage" in capsys.readouterr().out


def test_touch_test_refuses_without_real(capsys):
    assert cli.main(["touch-test", "--prompt", "red strawberry"]) == 1
    assert "--real" in capsys.readouterr().out


def test_objects_on_an_empty_db(tmp_path, monkeypatch, capsys):
    from robot_pick.memory import db

    monkeypatch.setattr(db, "DB_FILE", tmp_path / "o.db")
    monkeypatch.setattr(db.ObjectDB.__init__, "__defaults__", (tmp_path / "o.db", 0.03, 2))
    assert cli.main(["objects", "strawberry"]) == 0
    assert "no objects" in capsys.readouterr().out
