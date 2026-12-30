"""Reusable fixture suites plus disposable full evaluations across a SQLite restore."""

import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from hindsight import service
from hindsight.demo import write_demo
from hindsight.store import Store

ROOT = Path(__file__).resolve().parents[2]
SMALL = "Maple Ledger"
OPS = "Lantern Fleet"
SUITES = {
    SMALL: [
        "test_data",
        "test_prepare_read",
        "test_prepare_align",
        "test_prepare_convert",
        "test_prepare_shape",
        "test_prepare_cli",
        "test_product::test_cli_exit_codes",
    ],
    OPS: [
        "test_approvals",
        "test_locked",
        "test_store",
        "test_rollout_api",
        "test_fallbacks::test_a_late_report_does_not_hide_that_it_is_down_now",
        "test_proxy::test_when_a_model_is_down",
        "test_product::test_restart_marks_interrupted_runs",
        "test_following::test_a_restart_of_the_server_is_not_the_silence_of_a_router",
    ],
}


def restore(folder):
    original, copy = folder / "origin.db", folder / "restored.db"
    store = Store(original)
    store.add_project("west", "West", "operator")
    plans = {"default": ("better", "approve"), "west": ("hidden-harm", "block")}

    def run(slug):
        log, candidate, path = write_demo(plans[slug][0], folder / slug)
        connection = Store(original)
        job = service.prepare(
            connection,
            log,
            candidate,
            path.read_text(encoding="utf-8"),
            "cli",
            project=slug,
            actor=f"owner-{slug}",
        )
        return job.run, service.execute(connection, job)["verdict"]

    with ThreadPoolExecutor(2) as pool:
        done = dict(zip(plans, pool.map(run, plans), strict=True))
    with closing(sqlite3.connect(original)) as src, closing(sqlite3.connect(copy)) as dst:
        src.backup(dst)
    again = Store(copy)
    success = again.verify()["ok"] and store.verify()["ok"]
    for slug, (run_id, verdict) in done.items():
        success &= verdict == plans[slug][1] and store.get(run_id) == again.get(run_id)
        success &= [x["id"] for x in again.recent(project=slug)] == [run_id]
    return dict(
        company=OPS,
        case="restore",
        expected="pass",
        verdict="pass" if success else "fail",
        decisions_per_project=30_000,
        results={k: v[1] for k, v in done.items()},
    )


def incidents(company, quick):
    """Run only local tests and record actual pass counts. Never inherit a database URL."""
    with TemporaryDirectory() as d:
        folder = Path(d)
        report = folder / "results.xml"
        tests = SUITES[company]
        if quick:
            tests = (
                [
                    "test_prepare_convert::test_json_lines_become_a_file_the_gate_reads",
                    "test_data::test_rejects_duplicate_ids",
                ]
                if company == SMALL
                else [
                    "test_approvals::test_a_rollout_waits_for_another_person",
                    "test_rollout_api::test_observations_are_idempotent_and_validated",
                ]
            )
        items = [
            "tests/" + t.split("::")[0] + ".py" + ("::" + t.split("::")[1] if "::" in t else "")
            for t in tests
        ]
        result = subprocess.run(  # noqa: S603
            [sys.executable, "-m", "pytest", "--tb=short", f"--junitxml={report}", *items],
            cwd=ROOT,
            env={
                k: v for k, v in os.environ.items() if not k.startswith(("HINDSIGHT_", "PYTEST_"))
            },
            timeout=600,
        )
        cases = ElementTree.parse(report).findall(".//testcase")  # noqa: S314
        missed = [
            c.attrib["name"]
            for c in cases
            if any(c.find(k) is not None for k in ("failure", "error", "skipped"))
        ]
        return dict(
            company=company,
            case="incidents",
            expected="pass",
            verdict="fail" if result.returncode or missed or not cases else "pass",
            tests=len(cases),
            missed=missed,
        )
