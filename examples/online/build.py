"""Record the real dashboard as plain files, so that anyone can look at it without installing it.

    python examples/online/build.py --out _site

It starts Hindsight in a temporary folder, judges the demo models, runs two rollouts, and saves
every answer that a person with read access would get. The pages are the ones Hindsight ships;
only `recorded.js` is added, which answers from the recording instead of a server.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi.testclient import TestClient

import hindsight
from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.store import Store

HERE = Path(__file__).parent
STATIC = Path(hindsight.__file__).parent / "static"
REPOSITORY = "https://github.com/hamizmohd/Hindsight"
# What the server sends as headers, which a page of plain files must say itself.
POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "img-src 'self' data:; base-uri 'none'; form-action 'none'"
)
# The newest is on top of every list.
MODELS = ("broken-logging", "outdated", "worse", "hidden-harm", "llm-router", "better")
INTRO = """\
<aside class="example" aria-label="About this example">
  <p><strong>Hindsight v{version} · Read-only demo recorded with simulated customers.</strong>
  <span class="only-first">Hindsight judges a new pricing, offer or ranking model from
  decisions you already logged, before any customer sees it. Then it watches the rollout.</span></p>
  <p class="only-first"><strong>Your log must fit:</strong> the old system must have made its
  choices partly at random, and logged the probability of each choice. Without that, no method
  can say reliably what another model would have done.</p>
  <p data-only="#/rollouts/{stopped}"><strong>The harm in this rollout was added on
  purpose.</strong>
  The simulated customers did well in the first two steps. From the third step on, the new model
  was made to harm them, to show how Hindsight stops a rollout.</p>
  <ul class="only-first">
    <li><a href="#/evaluations/{better}">A model that may ship</a></li>
    <li><a href="#/evaluations/{hidden-harm}">Harm that the average hides</a></li>
    <li><a href="#/evaluations/{broken-logging}">A log that cannot be trusted</a></li>
    <li><a href="#/rollouts/{stopped}">A rollout that stopped itself, after we added harm</a></li>
  </ul>
  <div><a class="button primary small" href="{repository}">Get Hindsight, free</a></div>
</aside>
"""


def stable(name: str) -> str:
    """The same address in every recording, so that links to a report keep working."""
    return hashlib.sha256(f"hindsight example: {name}".encode()).hexdigest()[:32]


class Recorder:
    def __init__(self, folder: Path):
        db = folder / "example.db"
        app = create_app(db, token="recording")  # noqa: S106 - gone with the temporary folder
        self.client = TestClient(app, base_url="http://localhost")
        self.admin = {"Authorization": "Bearer recording"}
        visitor = create_key(Store(db), "Visitor", "viewer", "Example")["secret"]
        self.visitor = {"Authorization": f"Bearer {visitor}"}
        self.answers: dict[str, dict[str, Any]] = {}
        self.ids: dict[str, str] = {}

    def do(self, path: str, body: Any = None) -> Any:
        answer = self.client.post(path, json=body, headers=self.admin)
        answer.raise_for_status()
        return answer.json()

    def see(self, path: str) -> Any:
        """Ask as the visitor and keep the answer, also when it is a refusal."""
        answer = self.client.get(path, headers=self.visitor)
        if answer.status_code >= 500:
            raise RuntimeError(f"{path} answered {answer.status_code}")
        kind = answer.headers["content-type"]
        body = answer.json() if "json" in kind else answer.text
        self.answers[path] = {"status": answer.status_code, "type": kind, "body": body}
        return body

    def judge(self, scenario: str) -> str:
        run = str(self.do(f"/api/demo/{scenario}")["id"])
        self.ids[run] = stable(scenario)
        for _ in range(600):
            item = self.client.get(f"/api/evaluations/{run}", headers=self.admin).json()
            if item["status"] == "done":
                return run
            if item["status"] != "running":
                raise RuntimeError(f"{scenario}: {item['error']}")
            time.sleep(0.2)
        raise RuntimeError(f"{scenario} took too long")

    def roll_out(self, run: str, name: str, end: str) -> str:
        """Add simulated traffic until the rollout is where the example needs it."""
        plan = {"decisions_per_unit": 3}
        made = self.do("/api/rollouts", {"evaluation_id": run, "plan": plan})
        rollout = str(made["id"])
        self.ids[rollout] = stable(name)
        for _ in range(200):
            view = self.client.get(f"/api/rollouts/{rollout}", headers=self.admin).json()
            if view["state"] == end and (end != "running" or view["stage"] == 2):
                return rollout
            if view["state"] != "running":
                raise RuntimeError(f"{name} ended as {view['state']}, not {end}")
            said = view["decision"]
            if said and said["action"] == "advance" and said["stage"] == view["stage"]:
                self.do(f"/api/rollouts/{rollout}/advance")
                continue
            # The page says that this was done on purpose, and from which step on.
            harmful = end == "rolled_back" and view["stage"] >= 2
            effect = "harmful" if harmful else "good"
            self.do(f"/api/rollouts/{rollout}/simulate", {"effect": effect})
        raise RuntimeError(f"{name} did not reach {end}")


def record(folder: Path) -> tuple[dict[str, Any], dict[str, str]]:
    """The answers by address, and the lasting ids by name."""
    recorder = Recorder(folder)
    with recorder.client:
        runs = {scenario: recorder.judge(scenario) for scenario in MODELS}
        rollouts = {
            "stopped": recorder.roll_out(runs["better"], "stopped", "rolled_back"),
            "running": recorder.roll_out(runs["llm-router"], "running", "running"),
        }
        for path in (
            "/api/me", "/api/scenarios", "/api/projects", "/api/policies", "/api/approvals",
            "/api/rechecks", "/api/rechecks?active=true", "/api/evaluations?limit=200",
            "/api/rollouts?limit=200", "/api/audit?limit=200", "/api/audit/verify",
            "/api/keys", "/api/people", "/api/alerts", "/auth/options",
        ):  # fmt: skip
            recorder.see(path)
        for run in runs.values():
            item = recorder.see(f"/api/evaluations/{run}")
            recorder.see(f"/api/evaluations/{run}/report.html")
            recorder.see(f"/api/evaluations/{run}/report.md")
            recorder.see(f"/api/models/{item['project']}?name={quote(item['name'], safe='')}")
        for rollout in rollouts.values():
            recorder.see(f"/api/rollouts/{rollout}")
    text = json.dumps(recorder.answers, separators=(",", ":"), sort_keys=True)
    for given, lasting in recorder.ids.items():
        text = text.replace(given, lasting).replace(given[:8], lasting[:8])
    return json.loads(text), {k: recorder.ids[v] for k, v in {**runs, **rollouts}.items()}


def build(out: Path) -> dict[str, str]:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        answers, ids = record(Path(folder))
    shutil.copytree(STATIC, out / "static", ignore=shutil.ignore_patterns("index.html"))
    for name in ("recorded.js", "recorded.css"):
        shutil.copyfile(HERE / name, out / "static" / name)
    data = {"recorded": datetime.now(UTC).isoformat(timespec="seconds"), "answers": answers}
    (out / "recording.json").write_text(
        json.dumps(data, separators=(",", ":"), sort_keys=True), encoding="utf-8"
    )
    intro = INTRO.replace("{repository}", REPOSITORY).replace("{version}", hindsight.__version__)
    for name, lasting in ids.items():
        intro = intro.replace("{" + name + "}", lasting)
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    for old, new in (
        ('"/static/', '"static/'),
        (
            '<meta charset="utf-8">',
            '<meta charset="utf-8">\n'
            f'<meta http-equiv="Content-Security-Policy" content="{POLICY}">\n'
            '<meta name="description" content="Hindsight judges a new decision model from the '
            'decisions you already logged, before customers see it. A recorded example.">',
        ),
        (
            '<script src="static/theme.js"></script>',
            '<link rel="stylesheet" href="static/recorded.css">\n'
            '<script src="static/recorded.js"></script>\n<script src="static/theme.js"></script>',
        ),
        ('<main id="main"', intro + '<main id="main"'),
    ):
        if old not in page:
            raise RuntimeError(f"index.html no longer has {old}")
        page = page.replace(old, new)
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / ".nojekyll").touch()  # GitHub Pages then serves the files as they are
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("_site"))
    out = parser.parse_args().out
    for name, lasting in build(out).items():
        print(f"{name:<16} {lasting}")
    print(f"\nSaved in {out}. Look at it with: python -m http.server --directory {out}")


if __name__ == "__main__":
    main()
