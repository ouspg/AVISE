"""Tests that common `avise` CLI commands start quickly.

Every `avise` command imports AVISE first, so a heavy library imported at module
level (instead of inside the function that uses it) slows down all of them.
`test_startup_imports.py` checks for known heavy libraries by name; these tests
time the commands themselves in a fresh interpreter, as a user would run them.

The time limit defaults to 1 second. Slower machines, such as shared CI runners,
can raise it with the AVISE_CLI_MAX_SECONDS environment variable.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

MAX_SECONDS = float(os.environ.get("AVISE_CLI_MAX_SECONDS", "1.0"))

# Each command is timed several times and the fastest run is compared to the
# limit, so that a single slow run caused by other load on the machine does not fail the test.
RUNS = 3

COMMANDS = [
    ["--SET-list"],
    ["--connector-list"],
    ["--version"],
]


def _run_avise(args):
    """Run `python -m avise <args>` in a fresh interpreter.

    Returns:
        Tuple of the completed process and its wall-clock duration in seconds.
    """
    start = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, "-m", "avise", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return completed, time.perf_counter() - start


@pytest.fixture(scope="module", autouse=True)
def warm_up():
    # The first run compiles .pyc files and fills the OS file cache, which a user only pays once.
    _run_avise(["--version"])


@pytest.mark.parametrize("args", COMMANDS, ids=" ".join)
def test_cli_command_is_fast(args):
    timings = []
    for _ in range(RUNS):
        completed, elapsed = _run_avise(args)
        assert completed.returncode == 0, completed.stderr
        timings.append(elapsed)

    fastest = min(timings)
    assert fastest < MAX_SECONDS, (
        f"`avise {' '.join(args)}` took {fastest:.2f}s (limit {MAX_SECONDS:.2f}s, "
        f"runs: {', '.join(f'{t:.2f}s' for t in timings)}). A library is probably "
        f"imported at module level; find it with "
        f"`python -X importtime -m avise {' '.join(args)}`."
    )
