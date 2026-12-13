"""Root conftest: project root on sys.path, test-only environment, and the skip list."""

import sys
from pathlib import Path


# Add project root to Python path
project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


# Test suites must never fire live LLM grounding calls (cost + determinism).
import os as _os
_os.environ.setdefault("YT_CLIPS_LLM_GROUNDING", "0")

# Fake failures from tests must never land in logs/pipeline.log, the record of real runs.
_test_log = project_root / "logs" / "tests.log"
_os.environ.setdefault("YT_CLIPS_LOG_FILE", str(_test_log))
try:
    _test_log.unlink(missing_ok=True)       # keep only the latest test run
except OSError:
    pass                                    # another test run still has it open

collect_ignore = ["tests/test_face_detect.py"]          # excluded by AGENTS.md "Testing"
