"""After a rollout with a holdback: the service, the routers and the reporters together."""

import json
from pathlib import Path

import pytest
from tamper import edit
from test_kits import go, java, needs_go, needs_java, needs_node, node  # noqa: F401 - a fixture
from test_proxy import running
from test_rollout_api import approved, arm

from hindsight import flags, following, service
from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.cli import main
from hindsight.errors import ContractError
from hindsight.router import Router
from hindsight.sdk import RolloutReporter, assign
from hindsight.store import Conflict, Store

PLAN = {
    "stages": [0.5],
    "min_units_per_stage": 25,
    "holdback": 0.1,
    "decisions_per_unit": 1,
}  # a period needs 100 units


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "a.db")


def finished(store, plan=PLAN):
    rollout = service.start_rollout(store, approved(store), plan, "ana")["id"]
    service.observe(store, rollout, "end", arm(4000, 0.6, 0.0), arm(4000, 0.2, 0.3), "job", 0)
    return rollout


def send(store, rollout, key, new, old, units=(9000, 1000), stage=1):
    given = arm(units[0], new, 0.0), arm(units[1], old, 0.3)
    return service.observe(store, rollout, key, *given, "job", stage)


def actions(store, rollout):
    return [e["action"] for e in reversed(store.events(500)) if e["subject"] == rollout]


def test_without_a_holdback_nothing_changes(store):
    rollout = finished(store, {**PLAN, "holdback": 0})
    view = service.rollout_view(store, rollout)
    assert (view["state"], view["traffic_share"], view["watching"]) == ("completed", 1.0, False)
    assert view["report_stage"] is None and view["health"] is None
    for stage in (None, 0, 1):
        with pytest.raises(Conflict, match="final"):
            send(store, rollout, f"k{stage}", 0.6, 0.2, stage=stage)
    with pytest.raises(Conflict):
        service.end_watch(store, rollout, "ana")
    with pytest.raises(Conflict):
        service.abort(store, rollout, "x", "ana")


def test_a_model_that_ages_is_noticed_once_and_can_be_stopped(store):
    rollout = finished(store)
    view = service.rollout_view(store, rollout)
    assert (view["state"], view["traffic_share"], view["watching"]) == ("completed", 0.9, True)
    assert (view["report_stage"], view["period"]) == (1, 0)
    assert send(store, rollout, "a", 0.6, 0.2)["health"]["word"] == "good"
    for key in "bc":
        view = send(store, rollout, key, 0.2, 0.6)
    assert view["health"]["word"] == "aged" and view["period"] == 3
    assert view["state"] == "completed"  # a person decides
    assert actions(store, rollout).count("rollout.aged") == 1
    stopped = service.abort(store, rollout, "aged", "ana")
    assert (stopped["state"], stopped["traffic_share"]) == ("aborted", 0.0)
    assert not stopped["watching"]
    with pytest.raises(Conflict):
        send(store, rollout, "d", 0.6, 0.2)
    assert store.verify()["ok"], store.verify()


def test_everyone_can_be_given_the_new_model(store):
    rollout = finished(store)
    send(store, rollout, "a", 0.6, 0.2)
    view = service.end_watch(store, rollout, "ana")
    assert (view["traffic_share"], view["watching"]) == (1.0, False)
    for act in (service.end_watch, lambda s, r, a: send(s, r, "b", 0.6, 0.2)):
        with pytest.raises(Conflict):
            act(store, rollout, "ana")
    assert store.verify()["ok"], store.verify()


@pytest.mark.parametrize("stage", [None, 0, 2])
def test_late_results_of_the_rollout_are_refused(store, stage):
    """They were split at another share, which would look like a broken router."""
    with pytest.raises(Conflict, match="stage 1"):
        send(store, finished(store), "late", 0.6, 0.2, stage=stage)


def test_a_repeated_report_counts_once(store):
    rollout = finished(store)
    once = send(store, rollout, "a", 0.6, 0.2)
    assert send(store, rollout, "a", 0.6, 0.2)["periods"] == once["periods"]
    with pytest.raises(Conflict, match="different numbers"):
        send(store, rollout, "a", 0.5, 0.2)


def test_a_wrong_split_is_said_and_not_judged(store):
    rollout = finished(store)
    assert send(store, rollout, "a", 0.2, 0.6, units=(5000, 5000))["health"]["word"] == "mismatch"
    said = actions(store, rollout)
    assert "rollout.watch_mismatch" in said and "rollout.aged" not in said


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ("watching = 0", "without a record"),
        ("periods = '[]'", "later totals"),
        ("health = replace(health, 'aged', 'good')", "altered judgement"),
        ("health = NULL", "altered judgement"),
    ],
)
def test_nobody_can_hide_that_a_model_aged(store, change, problem):
    rollout = finished(store)
    send(store, rollout, "a", 0.2, 0.6)
    assert store.verify()["ok"], store.verify()
    edit(store, f"UPDATE rollouts SET {change}")  # noqa: S608 - from the list above
    checked = Store(store.target).verify()
    assert not checked["ok"] and problem in json.dumps(checked)


@pytest.mark.parametrize("holdback", [0.6, -0.1, True, "0.1", 0.0001])
def test_a_wrong_holdback_is_refused(store, holdback):
    with pytest.raises(ContractError):
        service.start_rollout(store, approved(store), {**PLAN, "holdback": holdback}, "ana")


def test_the_last_step_must_leave_enough_people(store):
    with pytest.raises(ContractError, match="last stage"):
        service.start_rollout(store, approved(store), {**PLAN, "stages": [0.95]}, "ana")


def test_a_flag_tool_follows_the_holdback(store):
    rollout = finished(store)

    def said():
        return [
            flags.one(store, rollout, {"context": {"targetingKey": f"u{i}"}}) for i in range(80)
        ]

    assert [s["variant"] for s in said()] == [assign(f"u{i}", rollout, 0.9) for i in range(80)]
    assert {(s["reason"], s["metadata"]["counts"]) for s in said()} == {("SPLIT", True)}
    service.end_watch(store, rollout, "ana")
    assert {(s["value"], s["metadata"]["counts"]) for s in said()} == {(True, False)}


def report(state, share, **sent):
    given = {"candidate": 0, "control": 0, "without_id": 0, **sent}
    return following.Report("a" * 32, state, share, max_age=60.0, **given)


def test_a_silent_router_is_never_forgotten_after_a_finished_rollout(store):
    """It keeps the last share without news, so silence is not a stop."""
    rollout = finished(store)
    service.report_router(store, rollout, report("completed", 0.9), "edge")
    assert service.rollout_view(store, rollout)["routers"][0]["status"] == "following"
    edit(store, "UPDATE router_reports SET at = '2020-01-01T00:00:00+00:00'")
    assert service.rollout_view(store, rollout)["routers"][0]["status"] == "silent"
    stopped = service.abort(store, rollout, "aged", "ana")
    assert stopped["routers"] and stopped["router_checked"] is None
    service.report_router(store, rollout, report("aborted", 0.0), "edge")
    assert service.rollout_view(store, rollout)["router_checked"]["automatic"]


def test_the_command_line(store, tmp_path, capsys):
    db = ["--db", str(tmp_path / "a.db")]
    run = approved(store)
    assert (
        main(
            [
                "rollout",
                "start",
                run,
                "--stages",
                "0.5",
                "--holdback",
                "0.1",
                "--decisions-per-unit",
                "1",
                *db,
            ]
        )
        == 0
    )
    assert service.list_rollouts(store)[0]["plan"]["holdback"] == 0.1
    rollout = finished(store)
    assert main(["rollout", "status", rollout, *db]) == 0
    assert "no results yet" in capsys.readouterr().out
    send(store, rollout, "a", 0.2, 0.6)
    assert main(["rollout", "status", rollout, *db]) == 1
    assert "has aged" in capsys.readouterr().out
    assert main(["rollout", "end-watch", rollout, *db]) == 0
    assert main(["rollout", "status", rollout, *db]) == 0


def test_a_python_service_counts_people_once_in_every_period(store, tmp_path):
    rollout = service.start_rollout(store, approved(store), PLAN, "ana")
    metrics = [m["name"] for m in rollout["metrics"]]
    with running(create_app(tmp_path / "a.db")) as port:
        url = f"http://127.0.0.1:{port}"
        reporter = RolloutReporter(url, rollout["id"], metrics, window=0)
        reporter.flush()
        people = [f"u{i}" for i in range(2500)]
        for p in people[:500]:
            reporter.expose(p, assign(p, rollout["id"], 0.5))
        service.observe(
            store, rollout["id"], "end", arm(4000, 0.6, 0.0), arm(4000, 0.2, 0.3), "x", 0
        )
        assert reporter.flush().discarded == 500  # split at the old share
        with Router(url, rollout["id"]) as router:
            assert router.share == 0.9
            sent = []
            for _ in range(3):
                for p in people:
                    route = router.route(p)
                    assert route.counts
                    reporter.expose(p, route.arm)
                    reporter.add(p, dict.fromkeys(metrics, 0))
                done = reporter.flush()
                sent.append((done.sent_candidate, done.sent_control))
                assert done.stage == 1
    new = sum(assign(p, rollout["id"], 0.9) == "candidate" for p in people)
    assert sent == [(new, 2500 - new)] * 3
    counts = service.rollout_view(store, rollout["id"])["periods"]
    assert counts == [{"candidate": new, "control": 2500 - new}] * 3


def counts_people_once(store, tmp_path, run):
    rollout = finished(store)
    metrics = [m["name"] for m in service.rollout_view(store, rollout)["metrics"]]
    keys = [create_key(store, r, r, "cli")["secret"] for r in ("router", "submitter")]
    with running(create_app(tmp_path / "a.db", token="t" * 32)) as port:
        said = json.loads(run(f"http://127.0.0.1:{port}", rollout, *metrics, *keys))
    new = sum(assign(f"u{i}", rollout, 0.9) == "candidate" for i in range(2500))
    assert (said["sent"], said["share"]) == ([[new, 2500 - new, 1]] * 3, 0.9)
    assert store.verify()["ok"], store.verify()


@needs_node
def test_a_javascript_service_counts_people_once_in_every_period(store, tmp_path):
    program = Path(__file__).parent / "kit_watch.mjs"
    counts_people_once(store, tmp_path, lambda *words: node(program, *words))


@needs_java
def test_a_java_service_counts_people_once_in_every_period(store, tmp_path, java):  # noqa: F811
    counts_people_once(store, tmp_path, lambda *words: java("KitRuns", "watch", *words))


@needs_go
def test_a_go_service_counts_people_once_in_every_period(store, tmp_path, go):  # noqa: F811
    counts_people_once(store, tmp_path, lambda *words: go("watch", *words))
