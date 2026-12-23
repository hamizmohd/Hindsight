"""The choices made while a messy file is prepared in the browser."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from hindsight.prepare.convert import convert
from hindsight.prepare.inspect import inspect
from hindsight.prepare.read import Reading
from hindsight.prepare.shape import Recipe

CODE = Path(__file__).parents[1] / "src" / "hindsight" / "static" / "prepare.js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js to run the form's code")


def run(body: str, **values: object) -> object:
    call = f"console.log(JSON.stringify((() => {{{body}}})() ?? null));"
    code = f"{CODE.read_text(encoding='utf-8')}\nconst v = {json.dumps(values)};\n{call}"
    done = subprocess.run(
        [str(NODE), "--input-type=module"], input=code, capture_output=True, text=True,
        encoding="utf-8", timeout=60,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def made(tmp_path, text: str, kind: str, change: str = "") -> list[str]:
    """What the server writes for the choices of the form."""
    path = tmp_path / "in.jsonl"
    path.write_text(text, encoding="utf-8")
    seen = inspect([path], Reading(skip_bad=True))
    how = run(
        "const c = firstChoices(v.seen, v.kind), at = c.columns;"
        f"{change}; return recipe(v.seen, c);",
        seen=seen, kind=kind,
    )  # fmt: skip
    skip, sort = how.pop("skip_bad"), how.pop("sort", None)
    convert(
        [path], tmp_path / "out.csv", Recipe(**how), how=Reading(skip_bad=skip), sort=sort,
        force=True,
    )  # fmt: skip
    return (tmp_path / "out.csv").read_text(encoding="utf-8").replace('"', "").splitlines()


def test_nested_probabilities_and_yes_no_are_suggested(tmp_path):
    rows = '{"id": 1, "p": {"a": 0.2, "b": 0.8}}\n{"id": 2, "p": {"b": 1}}\n'
    assert made(tmp_path, rows, "candidate") == ["id,p_a,p_b", "1,0.2,0.8", "2,0,1"]
    log = '{"id": 1, "won": "Yes"}\n{"id": 2, "won": "no"}\n'
    assert made(tmp_path, log, "logs") == ["id,won", "1,1", "2,0"]


def test_flat_probabilities_get_their_prefix(tmp_path):
    rows = '{"id": 7, "prob_a": 0.2, "score-b": 0.8}\n'
    assert made(tmp_path, rows, "candidate") == ["id,p_a,p_b", "7,0.2,0.8"]


def test_a_name_that_was_left_out_can_be_given_again(tmp_path):
    rows = '{"id": 1, "req": "x", "t": 2}\n{"id": 2, "req": "y", "t": 1}\n'
    change = 'at.id.use = "drop"; at.req.name = "id"; at.t.name = "time"; c.sort = "t"'
    assert made(tmp_path, rows, "logs", change) == ["id,time", "y,1", "x,2"]
    nested = '{"id": 1, "p_a": 9, "p_z": 9, "p": {"a": 0.2, "b": 0.8}}\n'
    change = 'at.p_a.use = at.p_z.use = "drop"'
    assert made(tmp_path, nested, "candidate", change) == ["id,p_a,p_b", "1,0.2,0.8"]


def test_what_stops_a_file(tmp_path):
    path = tmp_path / "in.jsonl"
    path.write_text('{"a": 1, "b": 2}\n{"a"', encoding="utf-8")
    seen = inspect([path], Reading(skip_bad=True))
    start = 'const c = firstChoices(v.seen, "logs"), at = c.columns;'
    assert "unreadable" in run(start + "return obstacle(v.seen, c)", seen=seen)
    start += "c.skipBad = true;"
    assert run(start + "return obstacle(v.seen, c)", seen=seen) is None
    assert "“a”" in run(start + 'at.b.name = " a"; return obstacle(v.seen, c)', seen=seen)
    assert "name" in run(start + 'at.b.name = " "; return obstacle(v.seen, c)', seen=seen)
    drop = 'at.a.use = at.b.use = "drop"; return obstacle(v.seen, c)'
    assert "at least one" in run(start + drop, seen=seen)


def test_files_the_form_cannot_read_itself():
    call = "return v.names.map((n) => readable(n.map((name) => ({ name }))))"
    names = [["a.csv"], ["a.PARQUET"], ["a.csv", "b.csv"], ["a.csv.gz"], ["a.json"]]
    assert run(call, names=names) == [True, True, False, False, False]
    call = "return [foreign('a;b\\n1;2\\n', ['a;b']), foreign('a,b\\n1,2\\n', ['a', 'b'])]"
    assert run(call) == [True, False]
    assert run("return [stem('log.jsonl.gz'), stem('a.b.csv'), stem('.csv')]") == [
        "log",
        "a.b",
        "log",
    ]


def test_another_order_is_noticed():
    call = """
const col = (values, unique = true) => ({ columns: [{ name: "id", unique, values }] });
return [otherOrder(col(["1", "2"]), col(["2", "1"]), "id"),
  otherOrder(col(["1", "2"]), col(["1"]), "id"),
  otherOrder(col(["1", "2"], false), col(["2", "1"]), "id"), otherOrder(null, col(["1"]), "id")]"""
    assert run(call) == [True, False, False, False]
