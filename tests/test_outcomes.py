"""Whether the new model could be reached is known a moment later. Nothing final may come before."""

import pytest
from test_fallbacks import A, B, begin, give, say, view, visit
from test_proxy import Model, running
from test_rollout_api import arm

from hindsight import following, service
from hindsight.api import create_app
from hindsight.auth import create_key
from hindsight.proxy import Proxy
from hindsight.router import Router
from hindsight.store import Conflict, Store

EVEN = arm(1000, converted=0.4, complained=0.01), arm(1000)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "a.db")


def state(seen):
    return seen["state"], seen["decision"]["action"]


@pytest.mark.parametrize("stages", [[0.5, 0.6], [0.5]])
def test_good_results_wait_until_the_routers_know(store, stages):
    """The report said that no request fell back, because none of them had ended yet."""
    rollout = begin(store, stages=stages)
    say(store, rollout, 1000, 0, share=0.5)
    assert state(give(store, rollout, "a", EVEN)) == ("running", "hold")
    say(store, rollout, 1000, 1000, share=0.5)
    now = view(store, rollout)
    assert state(now) == ("running", "hold") and now["fallbacks"]["too_high"]
    assert "could not be reached" in now["decision"]["reason"]
    assert state(give(store, rollout, "b", EVEN)) == ("running", "hold")


def test_results_that_come_before_the_first_counts(store):
    """A router says hello when it starts, long before it has sent anything to a model."""
    rollout = begin(store, stages=[0.5])
    say(store, rollout, 0, None, share=0, state="unknown")
    say(store, rollout, 0, None, share=0.5)
    assert state(give(store, rollout, "a", EVEN)) == ("running", "hold")
    say(store, rollout, 1000, 1000, share=0.5)
    assert state(view(store, rollout)) == ("running", "hold")


def test_it_goes_on_by_itself_once_all_routers_have_said_that_it_was_reached(store):
    rollout = begin(store, stages=[0.5])
    say(store, rollout, 500, 0, share=0.5)
    say(store, rollout, 500, 0, share=0.5, router=B)
    held = give(store, rollout, "a", EVEN)
    assert "2 routers" in held["decision"]["reason"]
    say(store, rollout, 510, 0, share=0.5)
    assert view(store, rollout)["state"] == "running"
    give(store, rollout, "b", EVEN)  # more results do not begin the wait again
    say(store, rollout, 510, 0, share=0.5, router=B)
    assert state(view(store, rollout)) == ("completed", "complete")
    assert store.verify_events()["ok"]


def test_pending_requests_are_unknown(store):
    rollout = begin(store, stages=[0.5])
    seen = say(store, rollout, 1000, 0, share=0.5, pending=1000)
    assert (seen["requests"], seen["answered"]) == (0, None)
    give(store, rollout, "a", EVEN)
    say(store, rollout, 1000, 0, share=0.5, pending=600)
    assert view(store, rollout)["state"] == "running"
    # What it had sent by then must be known. What came later need not be.
    seen = say(store, rollout, 1500, 10, share=0.5, pending=500)
    assert (seen["requests"], seen["answered"]) == (1000, 10)
    assert view(store, rollout)["state"] == "completed"


@pytest.mark.parametrize("stages", [[0.5, 0.6], [0.5]])
def test_a_real_router_that_reports_rarely_is_waited_for(tmp_path, store, stages, offline_port):
    rollout = begin(store, stages=stages)
    key = create_key(store, "edge", "router", "cli")["secret"]
    with (
        running(Model(b"old")) as old,
        running(create_app(tmp_path / "a.db", token="t" * 32)) as hindsight,
        Router(f"http://127.0.0.1:{hindsight}", rollout, key=key, refresh=30) as router,
        running(
            Proxy(
                router,
                control=f"http://127.0.0.1:{old}",
                candidate=f"http://127.0.0.1:{offline_port}",
                header="X-User",
            )
        ) as port,
    ):
        visit(port)
        assert view(store, rollout)["routers"][0]["candidate"] == 0  # nothing has been said yet
        held = give(store, rollout, "a", EVEN)
        assert state(held) == ("running", "hold") and "router" in held["decision"]["reason"]
        router._look()
        now = view(store, rollout)
        assert state(now) == ("running", "hold") and now["fallbacks"]["too_high"]
    assert view(store, rollout)["state"] == "running"


def test_harm_waits_for_nobody(store):
    rollout = begin(store, stages=[0.5])
    say(store, rollout, 1000, 0, share=0.5, pending=1000)
    harm = arm(1000, complained=0.3), arm(1000)
    assert give(store, rollout, "a", harm)["state"] == "rolled_back"


def test_without_routers_nothing_changes(store):
    without = begin(store, stages=[0.5])
    assert give(store, without, "a", EVEN)["state"] == "completed"


@pytest.mark.parametrize("share", [0.5, 0.3])
def test_a_router_that_cannot_answer_ends_the_wait(store, share):
    rollout = begin(store, stages=[0.5])
    say(store, rollout, 10, 0, share=share)
    assert give(store, rollout, "a", EVEN)["state"] == "running"
    if share != 0.5:  # it answers, but always about another step
        say(store, rollout, 20, 0, share=share)
        assert view(store, rollout)["state"] == "running"
    with pytest.MonkeyPatch.context() as patch:
        real = following.datetime

        class Moved(real):
            @classmethod
            def now(cls, tz=None):
                return real.now(tz) + following.timedelta(minutes=10)

        patch.setattr(following, "datetime", Moved)
        assert give(store, rollout, "b", EVEN)["state"] == "completed"


def test_an_advance_waits_too_and_then_stays_allowed(store):
    rollout = begin(store, stages=[0.5, 0.6])
    say(store, rollout, 100, 0, share=0.5)
    give(store, rollout, "a", EVEN)
    with pytest.raises(Conflict):
        service.advance(store, rollout, "ana")
    say(store, rollout, 110, 0, share=0.5)
    assert view(store, rollout)["decision"]["action"] == "advance"
    assert give(store, rollout, "b", EVEN)["decision"]["action"] == "advance"
    assert service.advance(store, rollout, "ana")["stage"] == 1
    assert store.verify_events()["ok"]


def test_a_small_router_does_not_speak_for_a_large_one(store):
    rollout = begin(store, stages=[0.5])
    say(store, rollout, 100, 0, share=0.5)
    seen = say(store, rollout, 100_000, None, share=0.5, router=B)
    assert (seen["requests"], seen["answered"], seen["unmeasured"]) == (100, 0, 100_000)
    seen = say(store, rollout, 100_400, None, share=0.5, router=B)
    assert seen["unmeasured"] == 100_400
    assert A != B
