import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autopilot import tracks
from autopilot.dcl.join import finished, layout, main
from autopilot.course import Gate


def test_layout_from_the_start(tmp_path):
    path = tmp_path / "track.json"
    path.write_text(json.dumps({"name": "t", "start": [1.0, 2.0, -1.5], "start_yaw": 0.3,
                                "gates": [{"center": [9.0, 2.0, -2.0], "yaw": 0.1}]}))
    (gate,), yaw = layout(path)
    np.testing.assert_allclose(gate.center, [8.0, 0.0, -0.5])
    assert (gate.yaw, yaw) == (0.1, 0.3)


def test_flies_until_silence(capsys):
    standin = subprocess.Popen([sys.executable, "-c",
                                "import time; time.sleep(3); from autopilot.dcl.standin import main; main()",
                                "--race", "--seed", "0", "--track", "qualifier1"],
                               stdout=subprocess.PIPE, text=True)
    try:
        main(["--races", "1"])
        assert standin.wait(timeout=30) == 0
    finally:
        standin.kill()
        standin.wait()
    summary = json.loads(standin.stdout.read().strip().splitlines()[-1])
    assert summary["gates"] >= 1
    assert "race 1 over" in capsys.readouterr().out


@pytest.mark.parametrize("position, expected", [
    ([20.3, 5.2, -2.1], True),  # in the opening of the last gate
    ([20.3, 6.0, -2.1], False),  # on its frame
    ([15.0, 2.5, -2.0], False),  # between two gates
])
def test_finished_only_in_an_opening(position, expected):
    route = (Gate(np.array([10.0, 0.0, -2.0]), 0.0), Gate(np.array([20.0, 5.0, -2.0]), 0.0))
    pilot = SimpleNamespace(estimator=SimpleNamespace(now=lambda: (np.array(position),)), _route=route,
                            _controller=SimpleNamespace(next_gate=1))
    assert finished(pilot) is expected


def test_learn_excludes_the_track_file():
    with pytest.raises(SystemExit):
        main(["--learn", "--track-file", "x.json"])


@pytest.mark.parametrize("name", ["qualifier1", "california"])
def test_track_files_match_our_tracks(name):
    gates, yaw = layout(Path(__file__).parent.parent / "tracks" / f"{name}.json")
    start, ours = tracks.TRACKS[name][:2]
    np.testing.assert_allclose([gate.center for gate in gates], [gate.center - start for gate in ours], atol=1e-3)
    np.testing.assert_allclose([gate.yaw for gate in gates], [gate.yaw for gate in ours], atol=1e-3)
    assert yaw == 0
