# Runs the realtime.js state-machine tests (scripted fake WebSocket) under Node.
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent / "js" / "realtime_state_test.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_realtime_js_state_machine():
    result = subprocess.run(["node", str(SCRIPT)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
