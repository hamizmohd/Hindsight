"""CLI process defaults must leave operator choices and library users alone."""

import os
import subprocess
import sys


def test_threads_set_only_on_entry_before_numerical_imports():
    env = dict(os.environ, OMP_NUM_THREADS="3")
    env.pop("OPENBLAS_NUM_THREADS", None)
    code = """
import os
import sys
from hindsight import __main__

assert "OPENBLAS_NUM_THREADS" not in os.environ

class Watch:
    def find_spec(self, fullname, path, target=None):
        if fullname == "hindsight.cli":
            assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
            assert os.environ["OMP_NUM_THREADS"] == "3"
            raise SystemExit(0)

sys.meta_path.insert(0, Watch())
__main__.main()
raise AssertionError("CLI imported too early")
"""
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=30)
