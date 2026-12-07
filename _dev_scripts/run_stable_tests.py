"""Run tests/test_stable_deferred.py via the local pytest shim."""
import sys

sys.path.insert(0, "/workspace/_dev_scripts")
sys.path.insert(0, "/workspace/src")
sys.path.insert(0, "/workspace/tests")

import pytest  # noqa: E402  (the local shim)

rc = pytest.run_module("test_stable_deferred")
sys.exit(rc)
