"""pytest setup shared by all tests.

pytest loads this file automatically before running the tests.
"""

import shutil
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

CLEAN_DIRS = [PROJECT_DIR / "facial_recognition", PROJECT_DIR / "tests"]

def pytest_sessionfinish(session, exitstatus):
    """After all tests finish, delete temporary files the run left behind."""
    for folder in CLEAN_DIRS:
        for cache in folder.rglob("__pycache__"):
            shutil.rmtree(cache, ignore_errors=True)
        for temp_file in folder.rglob("tempCodeRunnerFile.py"):
            temp_file.unlink(missing_ok=True)

    shutil.rmtree(PROJECT_DIR / ".pytest_cache", ignore_errors=True)