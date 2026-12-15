"""Run the click-through UI scripts under pytest.

test_ui_smoke.py and test_all_plots.py are plain scripts (``python file.py``),
so pytest never ran them: 0.13.6 shipped with "Cell [A] over time" crashing on
pandas 3, with the whole suite green. Each runs in its own process (a fresh
QApplication) and must end with its OK line.
"""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


@pytest.mark.parametrize("script, ok", [("test_ui_smoke.py", "UI SMOKE (0.11 session) OK"),
                                        ("test_all_plots.py", "ALL PLOTS OK")])
def test_ui_script(script, ok):
    prev_pp = os.environ.get("PYTHONPATH", "")
    pp = os.pathsep.join(p for p in (ROOT, HERE, prev_pp) if p)
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONPATH=pp)
    r = subprocess.run([sys.executable, os.path.join(HERE, script)], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0 and ok in r.stdout, (r.stdout + r.stderr)[-3000:]
