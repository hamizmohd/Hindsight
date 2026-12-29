import pytest
from test_rollout_api import approved

from hindsight import approvals, people, rechecks, service
from hindsight.auth import create_key
from hindsight.errors import ContractError
from hindsight.sso import Identity
from hindsight.store import Conflict, Store

PLAN = {"decisions_per_unit": 1}


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "a.db")
    store.keys = {}
    for name, role in (
        ("ana", "submitter"),
        ("ben", "submitter"),
        ("cy", "admin"),
        ("vi", "viewer"),
    ):
        store.keys[name] = create_key(store, name, role, "cli", "person")
    store.set_approvals("default", 1, "cy")
    return store


def submitted(store, actor="ana", place=None, **more):
    """`approved` always submits as the command line, so give the run a person."""
    begin = store.begin
    store.begin = lambda **given: begin(**given, actor=actor, place=place)
    try:
        return approved(store, **more)
    finally:
        del store.begin


def start(store, run):
    return service.start_rollout(store, run, PLAN, "ana")


def test_a_rollout_waits_for_another_person(store):
    run = submitted(store)
    with pytest.raises(Conflict, match="0 of the 1 approvals"):
        start(store, run)
    with pytest.raises(Conflict, match="You submitted this model"):
        approvals.approve(store, run, "ana")
    assert approvals.approve(store, run, "ben")["ready"]
    assert start(store, run)["state"] == "running"
    (event,) = [e for e in store.events() if e["action"] == "rollout.started"]
    assert event["detail"]["approved_by"] == ["ben"]
    assert store.verify_events()["ok"]


@pytest.mark.parametrize("name", ["local", "cli", "bootstrap"])
def test_a_shared_name_cannot_approve(store, name):
    with pytest.raises(Conflict, match="your own access key or company account"):
        approvals.approve(store, submitted(store), name)


def test_an_unknown_submitter_needs_one_more(store):
    """Whoever used the command line could otherwise approve their own model with their key."""
    run = submitted(store, actor="cli")
    assert not approvals.approve(store, run, "ana")["ready"]
    with pytest.raises(Conflict, match=r"1 of the 2 approvals.*not known who submitted"):
        start(store, run)
    assert approvals.approve(store, run, "ben")["ready"]
    start(store, run)


def rechecked(store, first, sender):
    """A model that `first` submitted, and that passed on a newer log which `sender` sent."""
    series = rechecks.start(store, submitted(store, first, verdict="insufficient_evidence"), "ana")
    newer = rechecks.Batch(series["id"], "week-2")
    return submitted(
        store, sender, lambda db, run, log: rechecks.claim(db, run, newer, log), name="Newer log"
    )


def test_a_newer_log_does_not_let_the_submitter_approve(store):
    """The job that sends the logs has its own key, but the model is still Ana's."""
    create_key(store, "exporter", "submitter", "cy", "person")
    run = rechecked(store, "ana", "exporter")
    for name in ("ana", "exporter"):
        with pytest.raises(Conflict, match="You submitted this model"):
            approvals.approve(store, run, name)
    assert "other people" in approvals.waiting(store, "ana")[0]["refusal"]
    with store.write() as db:  # given before this was refused
        db.execute(
            "INSERT INTO approvals (evaluation_id, actor, at) VALUES (?, 'ana', 'now')", (run,)
        )
    with pytest.raises(Conflict, match="0 of the 1"):
        start(store, run)
    assert approvals.approve(store, run, "ben")["ready"]
    start(store, run)


@pytest.mark.parametrize(
    ("first", "sender"), [("ana", "system"), ("cli", "ben"), ("ana", "nightly")]
)
def test_a_series_with_an_unknown_submitter_needs_one_more(store, first, sender):
    """Two people are enough: whichever of them submitted it, the other one agreed."""
    create_key(store, "nightly", "submitter", "cy")  # a program
    run = rechecked(store, first, sender)
    assert not approvals.approve(store, run, "ana")["ready"]
    with pytest.raises(Conflict, match=r"1 of the 2 approvals.*not known who submitted"):
        start(store, run)
    assert approvals.approve(store, run, "ben")["ready"]
    start(store, run)


def test_one_person_counts_once_and_may_change_their_mind(store):
    store.set_approvals("default", 2, "cy")
    run = submitted(store)
    approvals.approve(store, run, "ben")
    with pytest.raises(Conflict, match="already approved"):
        approvals.approve(store, run, "ben")
    assert approvals.withdraw(store, run, "ben")["given"] == []
    with pytest.raises(Conflict, match="have not approved"):
        approvals.withdraw(store, run, "ben")
    for name in ("ben", "cy"):
        approvals.approve(store, run, name)
    start(store, run)
    with pytest.raises(Conflict, match="already started"):
        approvals.withdraw(store, run, "ben")
    assert store.verify_events()["ok"]


def test_the_approval_of_a_revoked_key_does_not_count(store):
    run = submitted(store)
    approvals.approve(store, run, "ben")
    store.revoke_key(store.keys["ben"]["id"], "cy", bootstrap=False)
    with pytest.raises(Conflict, match="0 of the 1"):
        start(store, run)


def test_raising_the_number_applies_to_models_that_wait(store):
    run = submitted(store)
    approvals.approve(store, run, "ben")
    store.set_approvals("default", 2, "cy")
    with pytest.raises(Conflict, match="1 of the 2"):
        start(store, run)


def test_only_a_model_that_passed_can_be_approved(store):
    with pytest.raises(Conflict, match="Only a model that passed"):
        approvals.approve(store, submitted(store, verdict="block"), "ben")
    with pytest.raises(ContractError, match="No such evaluation"):
        approvals.approve(store, "gone", "ben")


def test_projects_that_do_not_ask_and_demos_are_as_before(store):
    demo = submitted(store, origin="demo", name="demo")
    assert start(store, demo)["state"] == "running"
    store.set_approvals("default", 0, "cy")
    run = submitted(store)
    assert approvals.view(store, run, "ben") is None
    with pytest.raises(Conflict, match="does not ask"):
        approvals.approve(store, run, "ben")
    start(store, run)


def test_a_number_nobody_could_reach_is_refused(store):
    with pytest.raises(Conflict, match=r"at least 4 access keys .* There are 3"):
        store.set_approvals("default", 3, "cy")
    for wrong in (-1, 6):
        with pytest.raises(ContractError, match="from 0 to 5"):
            store.set_approvals("default", wrong, "cy")
    with pytest.raises(ContractError, match="No project 'x'"):
        store.set_approvals("x", 1, "cy")


def test_people_with_a_company_account_can_approve(store):
    """They have one name for good, like a key, so the record says who approved."""
    people.sign_in(store, Identity("i", "1", "dora", "submitter"), 1)
    run = submitted(store)
    assert approvals.approve(store, run, "dora")["ready"]
    with pytest.raises(Conflict, match="already approved"):
        approvals.approve(store, run, "dora")
    mine = submitted(store, actor="dora", name="other")
    with pytest.raises(Conflict, match="You submitted this model"):
        approvals.approve(store, mine, "dora")
    assert start(store, run)["state"] == "running"
    assert store.verify_events()["ok"]


def test_the_approval_of_a_blocked_person_does_not_count(store):
    people.sign_in(store, Identity("i", "1", "dora", "submitter"), 1)
    run = submitted(store)
    approvals.approve(store, run, "dora")
    (dora,) = people.listed(store)
    people.set_blocked(store, dora["id"], True, "cy")
    with pytest.raises(Conflict, match="0 of the 1"):
        start(store, run)


def test_people_count_towards_the_number_that_can_be_asked_for(tmp_path):
    store = Store(tmp_path / "b.db")
    for n in "12":
        people.sign_in(store, Identity("i", n, f"person {n}", "submitter"), 1)
    store.set_approvals("default", 1, "cli")
    with pytest.raises(Conflict, match="There are 2"):
        store.set_approvals("default", 2, "cli")


def test_what_waits_is_listed_until_it_is_ready(store):
    run = submitted(store)
    submitted(store, verdict="block", name="other")
    (item,) = approvals.waiting(store, "ben")
    assert (item["id"], item["refusal"]) == (run, None)
    assert "other people" in approvals.waiting(store, "ana")[0]["refusal"]
    approvals.approve(store, run, "ben")
    assert approvals.waiting(store, "ben") == []


@pytest.mark.parametrize(
    ("statement", "problem"),
    [
        (
            "INSERT INTO approvals (evaluation_id, actor, at) VALUES ('{run}', 'ben', 'now')",
            "added or removed",
        ),
        ("UPDATE projects SET approvals_needed = 0", "different number of approvals"),
    ],
)
def test_editing_the_database_shows(store, statement, problem):
    run = submitted(store)
    assert store.verify_events()["ok"]
    with store.write() as db:
        db.execute(statement.format(run=run))
    assert problem in store.verify_events()["message"]
