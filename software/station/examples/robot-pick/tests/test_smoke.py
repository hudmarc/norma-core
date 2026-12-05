import importlib

import pytest

from robot_pick import ROOT, load_config
from robot_pick.app.cli import main


def test_config_loads_and_urdf_exists():
    cfg = load_config()
    assert (ROOT / cfg["urdf"]).resolve().is_file()
    assert len(cfg["arm"]["joints"]) == 7


@pytest.mark.parametrize("pkg", ["arm", "kin", "perception", "memory", "planning", "agent", "app"])
def test_subpackages_import(pkg):
    importlib.import_module(f"robot_pick.{pkg}")


def test_cli_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    assert "doctor" in capsys.readouterr().out


def test_viz_hello_writes_recording(tmp_path):
    out = tmp_path / "hello.rrd"
    assert main(["viz-hello", "--save", str(out)]) == 0
    assert out.stat().st_size > 0
