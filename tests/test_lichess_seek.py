"""Outgoing challenges -- the part that stops the bot waiting to be found.

Nothing here touches the network. What matters is the selection policy and
the idle discipline: who we are willing to play, and the guarantee that we
never have two games going at once, since two CPU-bound searches on the
same cores make both overrun their clocks.
"""

from __future__ import annotations

import pytest

from chessml.bot.lichess import BotRunner, Seeker, rank_opponents


def bot(name: str, rating: int, games: int = 500, prov: bool = False, speed: str = "bullet"):
    return {"username": name, "perfs": {speed: {"rating": rating, "games": games, "prov": prov}}}


class FakeClient:
    """Records calls instead of making them."""

    def __init__(self, bots=None, account=None, challenge_id="c1"):
        self.bots = bots if bots is not None else []
        self._account = account or {"id": "us", "username": "Us", "perfs": {"bullet": {"rating": 1500}}}
        self.challenge_id = challenge_id
        self.challenged: list[str] = []
        self.cancelled: list[str] = []
        self.declined: list[tuple[str, str]] = []

    def account(self):
        return self._account

    def online_bots(self, count: int = 200):
        return self.bots

    def create_challenge(self, username, clock_limit, clock_increment, rated=True):
        self.challenged.append(username)
        return self.challenge_id

    def cancel_challenge(self, challenge_id):
        self.cancelled.append(challenge_id)

    def decline_challenge(self, challenge_id, reason="generic"):
        self.declined.append((challenge_id, reason))

    def accept_challenge(self, challenge_id):
        pass


# --- who is worth playing ------------------------------------------------


def test_prefers_the_nearest_ratings():
    bots = [bot("far", 1800), bot("near", 1520), bot("mid", 1650)]

    picks = rank_opponents(bots, rating=1500, band=400)

    assert [b["username"] for b in picks] == ["near", "mid", "far"]


def test_drops_anyone_outside_the_band():
    """A game against a 3000 is an outcome Glicko already predicted."""
    bots = [bot("close", 1600), bot("miles_off", 3000)]

    picks = rank_opponents(bots, rating=1500, band=250)

    assert [b["username"] for b in picks] == ["close"]


def test_ignores_opponents_whose_own_rating_is_unsettled():
    """Their RD feeds into the update too -- 1500? vs 1500? teaches nobody."""
    bots = [bot("provisional", 1520, prov=True), bot("barely_played", 1530, games=3)]

    assert rank_opponents(bots, rating=1500, band=250) == []


def test_honours_the_cooldown_set():
    bots = [bot("recent", 1510), bot("fresh", 1550)]

    picks = rank_opponents(bots, rating=1500, band=250, exclude={"recent"})

    assert [b["username"] for b in picks] == ["fresh"]


def test_survives_bots_with_no_record_at_this_speed():
    bots = [{"username": "blitz_only", "perfs": {"blitz": {"rating": 1500, "games": 900}}}]

    assert rank_opponents(bots, rating=1500, band=250, speed="bullet") == []


# --- the seek loop -------------------------------------------------------


def test_challenges_when_idle():
    client = FakeClient(bots=[bot("target", 1510)])
    seeker = Seeker(client, is_idle=lambda: True)

    seeker.tick(now=0.0)

    assert client.challenged == ["target"]
    assert seeker.outstanding == "c1"


def test_does_not_stack_challenges():
    client = FakeClient(bots=[bot("target", 1510), bot("other", 1520)])
    seeker = Seeker(client, is_idle=lambda: True)

    seeker.tick(now=0.0)
    seeker.tick(now=1.0)

    # Which of the two it picked is deliberately random; that it picked
    # exactly one is the invariant.
    assert len(client.challenged) == 1


def test_retracts_its_challenge_once_a_game_starts():
    """A challenge accepted mid-game would queue a second concurrent game."""
    client = FakeClient(bots=[bot("target", 1510)])
    idle = True
    seeker = Seeker(client, is_idle=lambda: idle)
    seeker.tick(now=0.0)

    idle = False
    seeker.tick(now=1.0)

    assert client.cancelled == ["c1"]
    assert seeker.outstanding is None


def test_cancels_a_challenge_nobody_answered():
    client = FakeClient(bots=[bot("target", 1510)])
    seeker = Seeker(client, is_idle=lambda: True, challenge_ttl_s=30.0)
    seeker.tick(now=0.0)

    seeker.tick(now=100.0)

    assert client.cancelled == ["c1"]
    assert seeker.outstanding is None


def test_will_not_challenge_the_same_bot_twice_in_a_row():
    client = FakeClient(bots=[bot("only_one", 1510)])
    seeker = Seeker(client, is_idle=lambda: True, cooldown_s=900.0)
    seeker.tick(now=0.0)
    seeker.clear()

    seeker.tick(now=10.0)

    assert client.challenged == ["only_one"]


def test_a_refused_challenge_leaves_nothing_outstanding():
    client = FakeClient(bots=[bot("busy", 1510)], challenge_id=None)
    seeker = Seeker(client, is_idle=lambda: True)

    seeker.tick(now=0.0)

    assert seeker.outstanding is None


def test_a_failing_poll_does_not_end_the_loop():
    class Broken(FakeClient):
        def online_bots(self, count=200):
            raise RuntimeError("502")

    seeker = Seeker(Broken(), is_idle=lambda: True)

    seeker.tick(now=0.0)  # must not raise

    assert seeker.outstanding is None


def test_follows_our_rating_as_it_moves():
    client = FakeClient(bots=[bot("low", 1450), bot("high", 2050)])
    seeker = Seeker(client, is_idle=lambda: True, band=150)

    seeker.note_rating(2000)
    seeker.tick(now=0.0)

    assert client.challenged == ["high"]


# --- one game at a time --------------------------------------------------


@pytest.fixture()
def runner():
    return BotRunner(FakeClient(), engine=None, max_games=1)


def challenge(speed="bullet", challenger="someone"):
    return {
        "id": "x",
        "variant": {"key": "standard"},
        "speed": speed,
        "challenger": {"id": challenger, "name": challenger},
    }


def test_accepts_when_free(runner):
    assert runner.should_accept(challenge()) == (True, "")


def test_declines_with_later_when_already_playing(runner):
    runner.active.add("game1")

    ok, reason = runner.should_accept(challenge())

    assert not ok
    assert reason == "later"


def test_is_idle_tracks_the_game_count(runner):
    assert runner.is_idle()
    runner.active.add("game1")
    assert not runner.is_idle()
    runner.active.discard("game1")
    assert runner.is_idle()


def test_follows_the_seeded_rating_even_before_any_game():
    """Lichess seeds a BOT at 3000; opponent choice must still follow it.

    Overriding it with a low prior is the intuitive-looking mistake: it
    pairs us with opponents we beat, which Glicko already predicts, so
    the rating barely moves while RD shrinks. Chasing the wrong number
    downwards against strong opponents is what actually converges.
    """
    client = FakeClient(
        account={"id": "us", "perfs": {"bullet": {"rating": 3000, "games": 0, "prov": True}}}
    )
    runner = BotRunner(client, engine=None, assumed_rating=1500)

    assert runner.rating() == 3000


def test_follows_the_rating_down_as_losses_land():
    client = FakeClient(
        account={"id": "us", "perfs": {"bullet": {"rating": 2100, "games": 4, "prov": True}}}
    )
    runner = BotRunner(client, engine=None, assumed_rating=1500)

    assert runner.rating() == 2100


def test_falls_back_to_the_prior_with_no_record_at_all():
    runner = BotRunner(FakeClient(account={"id": "us"}), engine=None, assumed_rating=1600)

    assert runner.rating() == 1600


def test_still_refuses_variants_and_wrong_speeds(runner):
    assert runner.should_accept(challenge(speed="rapid"))[1] == "timeControl"
    odd = challenge()
    odd["variant"] = {"key": "atomic"}
    assert runner.should_accept(odd)[1] == "variant"
