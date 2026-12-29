import re
from pathlib import Path

import inferlab

ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_pyproject_and_readme():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    assert match is not None
    assert match.group(1) == inferlab.__version__

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    tag = re.search(r"@v(\d+\.\d+\.\d+)", readme)
    assert tag is not None
    assert tag.group(1) == inferlab.__version__
