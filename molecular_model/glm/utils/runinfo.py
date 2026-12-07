"""Write config.yaml (full config), git_commit.txt and code.diff into every train/eval output directory.

code.diff = `git diff HEAD` (tracked changes) + diffs of all untracked files against empty, so the src/ and helper/
code can be fully restored from code.diff even before the repo has any commit.
"""
import subprocess
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]


def _git(*args, check=True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=check)


def write_run_info(outdir: Path, config: dict) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    head = _git("rev-parse", "--verify", "HEAD", check=False)
    has_head = head.returncode == 0
    (outdir / "git_commit.txt").write_text((head.stdout.strip() if has_head else "NO_COMMIT (repo has no commit yet)") + "\n")
    parts = [_git("diff", "HEAD", "--", "src", "helper").stdout] if has_head else []
    untracked = _git("ls-files", "--others", "--exclude-standard", "--", "src", "helper").stdout.split()
    for f in untracked:
        # git diff --no-index returns 1 when files differ; this is expected
        parts.append(_git("diff", "--no-index", "--", "/dev/null", f, check=False).stdout)
    (outdir / "code.diff").write_text("".join(parts))
