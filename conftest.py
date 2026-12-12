"""Root conftest: project root on sys.path, and the skip list.

SKIP LIST (owner decision 2026-12-12): face_os is a separate system. Its suite is never
collected from this repo, not even by `pytest .` or `pytest face_os/tests`. Only someone who
works on face_os itself sets RUN_FACE_OS_TESTS=1.
"""

import sys
from pathlib import Path


# Add project root to Python path
project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


# Test suites must never fire live LLM grounding calls (cost + determinism).
import os as _os
_os.environ.setdefault("YT_CLIPS_LLM_GROUNDING", "0")

collect_ignore = ["tests/test_face_detect.py"]          # excluded by AGENTS.md "Testing"
if _os.environ.get("RUN_FACE_OS_TESTS") != "1":
    collect_ignore += ["face_os"]
    collect_ignore_glob = ["face_os/*"]
