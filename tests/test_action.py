"""The script of the GitHub Action, run as GitHub runs it: by bash, with its inputs as variables."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ACTION = (Path(__file__).parent.parent / "action.yml").read_text(encoding="utf-8")


def bash():
    if os.name != "nt":
        return shutil.which("bash")
    # Not the bash of Windows itself, which starts Linux. GitHub uses the one that Git brings.
    git = shutil.which("git")
    places = [p / "bin" / "bash.exe" for p in Path(git).resolve().parents] if git else []
    return next((str(p) for p in places if p.exists()), None)


BASH = bash()
pytestmark = pytest.mark.skipif(not BASH and not os.environ.get("CI"), reason="needs bash")


def script(step):
    block = ACTION.split(f"- name: {step}\n")[1].split("run: |\n")[1]
    lines = []
    for line in block.splitlines():
        if line.strip() and not line.startswith(" " * 8):
            break
        lines.append(line[8:])
    return "\n".join(lines)


@pytest.fixture
def run(tmp_path):
    """Hindsight is replaced by a program that notes what it was asked and ends as told."""
    fake = tmp_path / "fake.sh"
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > asked.txt\nexit "$FAKE_CODE"\n', newline="\n")
    fake.chmod(0o755)

    def go(database="hindsight.db", code=0):
        out = tmp_path / "output.txt"
        out.write_text("")
        env = {
            **os.environ,
            "HS_LOGS": "log.csv",
            "HS_CANDIDATE": "new.csv",
            "HS_POLICY": "policy.toml",
            "HS_DATABASE": database,
            "HS_PROJECT": "default",
            "HS_REPORT": "",
            "HINDSIGHT_PYTHON": "./fake.sh",
            "GITHUB_OUTPUT": "output.txt",
            "FAKE_CODE": str(code),
        }
        done = subprocess.run(  # with the options GitHub gives to `shell: bash`
            [BASH, "--noprofile", "--norc", "-eo", "pipefail", "-c", script("Evaluate")],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
        assert done.returncode == code, done.stderr
        return done.stdout, out.read_text().strip()

    go.folder = tmp_path
    return go


@pytest.mark.parametrize(
    "code, verdict", [(0, "approve"), (1, "block"), (2, "insufficient_evidence"), (3, "error")]
)
def test_the_step_ends_like_the_gate(run, code, verdict):
    assert run(code=code)[1] == f"verdict={verdict}"
    assert "--db=hindsight.db" in (run.folder / "asked.txt").read_text().splitlines()


@pytest.mark.parametrize("empty", [False, True])
def test_a_new_database_is_announced_with_the_fix(run, empty):
    if empty:
        (run.folder / "gate.db").touch()
    said, _ = run("gate.db", code=1)
    warnings = [line for line in said.splitlines() if line.startswith("::warning ")]
    assert len(warnings) == 1
    assert "new database" in warnings[0] and "INTEGRATION.md#in-github-actions" in warnings[0]
    # The fix can be copied as it stands, with the caller's own file name.
    assert said.count("path: gate.db") == 2
    assert said.count("key: hindsight-${{ github.run_id }}-${{ github.run_attempt }}") == 2
    assert "actions/cache/restore@" in said and "actions/cache/save@" in said
    assert "if: always()" in said


def test_a_database_that_came_along_is_not_announced(run):
    (run.folder / "hindsight.db").write_bytes(b"SQLite format 3\0")
    assert "::warning" not in run()[0]


def test_a_database_server_is_not_announced(run):
    assert "::warning" not in run("postgresql://hindsight@db.example/hindsight")[0]


def test_a_file_name_cannot_give_orders_to_github(run):
    said, _ = run("x\n::error::made up\r::error::again")
    assert not re.search(r"^\s*::error", said.replace("\r", "\n"), re.M)


def test_the_script_takes_nothing_from_expressions():
    """GitHub would fill in ${{ }} before bash reads the script, also inside a printed example."""
    assert "${{" not in script("Evaluate") and "${{" not in script("Install Hindsight")
