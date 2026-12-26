import json
import subprocess
import sys

import numpy as np

from autopilot.dcl.join import layout, main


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
