"""Modules removed in the 2026-12-07 and 2026-12-13 cleanups.

Each path was unreachable from the pipeline entry points or was theatre telemetry
(recorded, never read). Bring one back only with a caller that decides something.
"""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REMOVED = (
    "automation/colab.py", "automation/kaggle.py", "automation/env.py",
    "automation/worker.py", "worker.py", "automation/memory", "automation/providers",
    "automation/packaging_design.py", "automation/instagram/integration.py",
    "utils/face_restore.py", "utils/ocr.py", "video_analyzer.py", "prompts.py",
    # Phase 1b: the post-hoc dead-day shift caused duplicate publish times (B3);
    # avoid_days itself went 2026-12-17 (owner: self-learning not now).
    "automation/scheduling.py",
    # Phase 2 D1–D3: CUDA-only premium/super-res stack, the never-used post-render
    # `--mode` enhancement, and the disabled hook overlay with its audit (A5).
    "premium_analyzer.py", "premium_render.py", "utils/super_res.py",
    "utils/torchvision_compat.py", "ref_grade.py", "face_mapper.py",
    "automation/clip_selection/hook_auditor.py",
    # 2026-12-13: nothing imported these.
    "automation/seo/context_engine.py", "utils/face_reference.py",
    # 2026-12-13: moved to its own project, ../face-os.
    "face_os", "face_os_config.yaml",
    # 2026-12-17 (owner): long-form and self-learning are not wanted now.
    "automation/longform", "automation/seo/analytics_report.py",
    "shorts_intelligence/learner.py", "shorts_intelligence/policy.py",
    "shorts_intelligence/evaluation.py", "shorts_intelligence/reporting.py",
)


def test_removed_modules_stay_removed():
    assert [path for path in REMOVED if (ROOT / path).exists()] == []


def test_no_tracked_code_imports_a_removed_module():
    patterns = ["automation.memory", "automation.providers", "automation.colab",
                "automation.kaggle", "automation.env", "automation.worker",
                "automation.longform", "shorts_intelligence.learner", "shorts_intelligence.policy",
                "apply_selection_policy",
                "packaging_design", "instagram.integration", "face_restore",
                "utils.ocr", "import video_analyzer", "import prompts", "from prompts",
                "import worker", "from worker",
                "automation.scheduling", "from automation import scheduling",
                "premium_analyzer", "premium_render", "super_res", "torchvision_compat",
                "ref_grade", "face_mapper", "hook_auditor",
                "context_engine", "face_reference", "face_os"]
    # --untracked: a new file that is not yet `git add`-ed must be caught before commit.
    args = ["git", "grep", "-n", "-w", "-F", "--untracked"]
    for pattern in patterns:
        args += ["-e", pattern]
    args += ["--", "*.py", ":!tests/test_removed_junk.py"]
    out = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    # git grep exits 1 for "no match"; anything else (128 = git error) must not pass silently.
    assert out.returncode in (0, 1), out.stderr
    assert out.stdout == "", out.stdout
