"""Lichess Bot API client -- the net's route to actually playing games.

Lichess supports bots officially: a BOT account streams you game state and
accepts UCI moves over HTTP, which is why this project targets it instead of
scraping a board off screen. Docs: https://lichess.org/api#tag/Bot

You need a personal access token with the `bot:play` scope, from
https://lichess.org/account/oauth/token/create, on an account that has never
played a game. Put it in the LICHESS_TOKEN environment variable.

    python -m chessml.bot.lichess upgrade          # one-time, irreversible
    python -m chessml.bot.lichess play checkpoints/latest.pt
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

import chess
import requests

from ..base import NetEngine, budget_ms, build_player, load_engine
from ..book import with_book

BASE_URL = "https://lichess.org"
STANDARD_VARIANTS = {"standard", "fromPosition"}
DEFAULT_SPEEDS = {"bullet", "blitz"}

# An opponent whose own rating is provisional tells us little: Glicko moves
# our rating by their certainty as well as ours, so a 1500?-vs-1500? game
# barely narrows either RD. Require a settled opponent.
MIN_OPPONENT_GAMES = 50


class LichessClient:
    def __init__(self, token: str, base_url: str = BASE_URL):
        if not token:
            raise ValueError("no token -- set LICHESS_TOKEN or pass --token")
        self.base_url = base_url
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {token}"

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def account(self) -> dict:
        r = self.session.get(self._url("/api/account"), timeout=10)
        r.raise_for_status()
        return r.json()

    def upgrade_to_bot(self) -> None:
        r = self.session.post(self._url("/api/bot/account/upgrade"), timeout=10)
        r.raise_for_status()

    def stream_events(self):
        yield from self._stream("/api/stream/event")

    def stream_game(self, game_id: str):
        yield from self._stream(f"/api/bot/game/stream/{game_id}")

    def _stream(self, path: str):
        """Iterate an ndjson stream, skipping the blank keepalive lines."""
        with self.session.get(self._url(path), stream=True, timeout=(10, 65)) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line:
                    yield json.loads(line)

    def accept_challenge(self, challenge_id: str) -> None:
        self.session.post(self._url(f"/api/challenge/{challenge_id}/accept"), timeout=10)

    def decline_challenge(self, challenge_id: str, reason: str = "generic") -> None:
        self.session.post(
            self._url(f"/api/challenge/{challenge_id}/decline"),
            data={"reason": reason},
            timeout=10,
        )

    def make_move(self, game_id: str, move: chess.Move) -> bool:
        r = self.session.post(
            self._url(f"/api/bot/game/{game_id}/move/{move.uci()}"), timeout=10
        )
        return r.ok

    def online_bots(self, count: int = 200) -> list[dict]:
        """Snapshot of the bots currently online.

        This is the only route to a self-started game. `/api/board/seek`
        posts a lobby seek, but the Board API refuses BOT accounts by
        design, so a bot cannot advertise itself in the pool -- it either
        waits to be challenged or challenges someone directly.
        """
        r = self.session.get(
            self._url("/api/bot/online"), params={"nb": count}, stream=True, timeout=(10, 30)
        )
        r.raise_for_status()
        return [json.loads(line) for line in r.iter_lines() if line]

    def create_challenge(
        self, username: str, clock_limit: int, clock_increment: int, rated: bool = True
    ) -> str | None:
        """Challenge `username`; returns the challenge id, or None if refused.

        Refusal is routine rather than exceptional -- the opponent may have
        gone offline, be mid-game, or decline bots outright -- so this
        reports it in the return value instead of raising.
        """
        r = self.session.post(
            self._url(f"/api/challenge/{username}"),
            data={
                "rated": "true" if rated else "false",
                "clock.limit": clock_limit,
                "clock.increment": clock_increment,
                "variant": "standard",
                "color": "random",
            },
            timeout=10,
        )
        if not r.ok:
            return None
        body = r.json()
        return body.get("id") or body.get("challenge", {}).get("id")

    def cancel_challenge(self, challenge_id: str) -> None:
        self.session.post(self._url(f"/api/challenge/{challenge_id}/cancel"), timeout=10)


def rank_opponents(
    bots: list[dict],
    rating: int,
    band: int,
    speed: str = "bullet",
    exclude: set[str] = frozenset(),
) -> list[dict]:
    """Online bots worth challenging, nearest rating first.

    Glicko-2 narrows RD fastest against opponents near your own strength:
    losing to a 3000 or beating a 1200 is the outcome it already predicted,
    so it barely moves the estimate. Everything outside `band` is dropped
    for that reason rather than out of politeness.
    """
    ours = rating
    picks = []
    for bot in bots:
        name = bot.get("username", "")
        if not name or name.lower() in exclude:
            continue
        perf = (bot.get("perfs") or {}).get(speed) or {}
        their = perf.get("rating")
        if not their or perf.get("prov") or perf.get("games", 0) < MIN_OPPONENT_GAMES:
            continue
        if abs(their - ours) > band:
            continue
        picks.append(bot)
    return sorted(picks, key=lambda b: abs(b["perfs"][speed]["rating"] - ours))


class Seeker:
    """Issues outgoing challenges so the bot does not wait to be found.

    A fresh BOT account is invisible -- provisional 1500, no games, nobody
    hunting it -- so sitting on the event stream yields a trickle. This
    keeps one challenge outstanding whenever the bot is idle, which is what
    turns a rating estimate from a week's wait into an evening's.

    One game at a time, deliberately. Search is CPU-bound, so two
    concurrent games split the same cores and *both* overrun their move
    budget; two lost-on-time games are worse than one played properly.
    """

    def __init__(
        self,
        client: LichessClient,
        is_idle,
        speed: str = "bullet",
        clock: tuple[int, int] = (60, 1),
        band: int = 250,
        poll_s: float = 15.0,
        challenge_ttl_s: float = 45.0,
        cooldown_s: float = 900.0,
    ):
        self.client = client
        self.is_idle = is_idle
        self.speed = speed
        self.clock = clock
        self.band = band
        self.poll_s = poll_s
        self.challenge_ttl_s = challenge_ttl_s
        self.cooldown_s = cooldown_s
        self.outstanding: str | None = None
        self._sent_at = 0.0
        self._cooldown: dict[str, float] = {}
        self._rating = 1500
        self._lock = threading.Lock()

    def note_rating(self, rating: int) -> None:
        """Follow our own rating, so the target band moves with it."""
        with self._lock:
            self._rating = rating

    def clear(self) -> None:
        """A challenge resolved -- accepted, declined or cancelled."""
        with self._lock:
            self.outstanding = None

    def _fresh_cooldowns(self, now: float) -> set[str]:
        return {u for u, until in self._cooldown.items() if until > now}

    def tick(self, now: float) -> None:
        """One pass of the seek loop. Separated from the sleep so it tests."""
        if not self.is_idle():
            # Mid-game: a challenge that lands now would queue a second
            # concurrent game, so retract it.
            if self.outstanding:
                self.client.cancel_challenge(self.outstanding)
                self.clear()
            return

        if self.outstanding:
            if now - self._sent_at > self.challenge_ttl_s:
                self.client.cancel_challenge(self.outstanding)
                self.clear()
            return

        with self._lock:
            rating = self._rating
        try:
            bots = self.client.online_bots()
        except Exception as exc:  # a flaky poll must not end the seek loop
            print(f"seek: could not list bots ({exc!r})", file=sys.stderr)
            return

        candidates = rank_opponents(
            bots, rating, self.band, self.speed, exclude=self._fresh_cooldowns(now)
        )
        if not candidates:
            print(f"seek: nobody online within {self.band} of {rating}")
            return

        # Nearest-first, but not deterministically nearest: always picking
        # the single closest bot would replay the same pairing every cycle
        # and Glicko learns less from a repeated opponent than a varied one.
        target = random.choice(candidates[:8])
        name = target["username"]
        their = target["perfs"][self.speed]["rating"]
        self._cooldown[name.lower()] = now + self.cooldown_s

        challenge_id = self.client.create_challenge(name, *self.clock)
        if challenge_id:
            with self._lock:
                self.outstanding = challenge_id
            self._sent_at = now
            print(f"seek: challenged {name} ({their}) as {rating}")
        else:
            print(f"seek: {name} would not take a challenge")

    def run(self) -> None:
        while True:
            try:
                self.tick(time.monotonic())
            except Exception as exc:
                print(f"seek: {exc!r}", file=sys.stderr)
            time.sleep(self.poll_s)


class BotRunner:
    def __init__(
        self,
        client: LichessClient,
        engine: NetEngine,
        allowed_users: set[str] | None = None,
        speeds: set[str] | None = None,
        max_games: int = 1,
        assumed_rating: int = 1500,
    ):
        self.client = client
        self.engine = engine
        self.allowed_users = {u.lower() for u in allowed_users} if allowed_users else None
        self.speeds = speeds or DEFAULT_SPEEDS
        self.max_games = max_games
        self.assumed_rating = assumed_rating
        self.active: set[str] = set()
        self._lock = threading.Lock()
        self.seeker: Seeker | None = None
        account = client.account()
        self.account_id = account["id"].lower()
        print(f"playing as {self.account_id}")

    def rating(self, speed: str = "bullet") -> int:
        """Glicko's estimate of us, which is what opponent choice follows.

        Lichess seeds a BOT account at 3000 with RD 500 -- this account
        read 1500 before the upgrade and 3000 immediately after, with no
        games played. That is far above what this net plays at, but
        chasing it downwards is the fast path rather than a problem to
        fix: with RD that wide, losing to opponents the estimate calls our
        equals moves us hundreds of points a game. Measured here, one loss
        to a 3035 took us 3000 -> 2780.

        Anchoring on a low prior instead is the trap, and it is the
        intuitive-looking mistake. It pairs us with opponents we beat,
        which the estimate already predicts, so the rating barely moves
        while RD shrinks -- locking the wrong number in rather than
        correcting it. `assumed_rating` is only a fallback for when
        Lichess reports no record at all.
        """
        perf = (self.client.account().get("perfs") or {}).get(speed) or {}
        return int(perf.get("rating", self.assumed_rating))

    def is_idle(self) -> bool:
        with self._lock:
            return len(self.active) < self.max_games

    def should_accept(self, challenge: dict) -> tuple[bool, str]:
        if challenge.get("variant", {}).get("key") not in STANDARD_VARIANTS:
            return False, "variant"
        if challenge.get("speed") not in self.speeds:
            return False, "timeControl"
        challenger = challenge.get("challenger", {}).get("id", "").lower()
        if self.allowed_users is not None and challenger not in self.allowed_users:
            return False, "generic"
        if not self.is_idle():
            # Search is CPU-bound; a second concurrent game would make both
            # overrun their clocks. "later" tells the challenger to retry.
            return False, "later"
        return True, ""

    def run(self) -> None:
        if self.seeker is not None:
            self.seeker.note_rating(self.rating())
            threading.Thread(target=self.seeker.run, daemon=True).start()
        print("waiting for challenges (ctrl-c to stop)")
        for event in self.client.stream_events():
            kind = event.get("type")
            if kind == "challenge":
                challenge = event["challenge"]
                # Our own outgoing challenges echo back on this stream;
                # accepting one would be answering ourselves.
                if challenge.get("challenger", {}).get("id", "").lower() == self.account_id:
                    continue
                ok, reason = self.should_accept(challenge)
                who = challenge.get("challenger", {}).get("name", "?")
                if ok:
                    print(f"accepting {challenge['id']} from {who}")
                    self.client.accept_challenge(challenge["id"])
                else:
                    print(f"declining {challenge['id']} from {who} ({reason})")
                    self.client.decline_challenge(challenge["id"], reason)
            elif kind in ("challengeDeclined", "challengeCanceled"):
                # Worth logging: roughly half of outgoing challenges end
                # here, and without a line the seek loop just goes quiet
                # for a cycle and looks stalled.
                who = event.get("challenge", {}).get("destUser", {}).get("name", "?")
                print(f"seek: {who} declined")
                if self.seeker is not None:
                    self.seeker.clear()
            elif kind == "gameStart":
                game_id = event["game"]["id"]
                with self._lock:
                    self.active.add(game_id)
                if self.seeker is not None:
                    self.seeker.clear()
                threading.Thread(target=self._play_game, args=(game_id,), daemon=True).start()
            elif kind == "gameFinish":
                with self._lock:
                    self.active.discard(event["game"]["id"])
                if self.seeker is not None:
                    # The rating has just moved; retarget the band on it.
                    try:
                        rating = self.rating()
                        self.seeker.note_rating(rating)
                        print(f"rating now {rating}")
                    except Exception:
                        pass

    def _play_game(self, game_id: str) -> None:
        print(f"[{game_id}] started")
        try:
            board = chess.Board()
            our_colour = None
            for state in self.client.stream_game(game_id):
                kind = state.get("type")

                if kind == "gameFull":
                    initial_fen = state.get("initialFen", "startpos")
                    board = chess.Board() if initial_fen == "startpos" else chess.Board(initial_fen)
                    our_colour = (
                        chess.WHITE
                        if state["white"].get("id", "").lower() == self.account_id
                        else chess.BLACK
                    )
                    game_state = state["state"]
                elif kind == "gameState":
                    game_state = state
                else:
                    continue  # chatLine, opponentGone

                if game_state.get("status") != "started":
                    print(f"[{game_id}] finished: {game_state.get('status')}")
                    return

                live = board.copy()
                for uci in game_state.get("moves", "").split():
                    live.push_uci(uci)

                if live.turn != our_colour or live.is_game_over():
                    continue

                ply = len(game_state.get("moves", "").split())
                remaining = game_state["wtime"] if our_colour == chess.WHITE else game_state["btime"]
                increment = game_state["winc"] if our_colour == chess.WHITE else game_state["binc"]
                allowance = budget_ms(remaining, increment, ply)

                # A search engine can use the clock allowance; the raw
                # policy engine ignores it and answers instantly.
                if getattr(self.engine, "timed", False):
                    choice = self.engine.choose(live, budget_ms=allowance)
                else:
                    choice = self.engine.choose(live)
                print(
                    f"[{game_id}] ply {ply}: {live.san(choice.move)} "
                    f"(p={choice.confidence:.2f} v={choice.value:+.2f} "
                    f"clock={remaining / 1000:.1f}s budget={allowance:.0f}ms)"
                )
                if not self.client.make_move(game_id, choice.move):
                    print(f"[{game_id}] move {choice.move.uci()} rejected", file=sys.stderr)
        except Exception as exc:  # a dead game thread should not kill the bot
            print(f"[{game_id}] error: {exc!r}", file=sys.stderr)
        finally:
            # gameFinish clears this too, but a dropped stream means it may
            # never arrive -- and a stuck entry would idle the bot forever.
            with self._lock:
                self.active.discard(game_id)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["play", "upgrade", "whoami"])
    p.add_argument("checkpoint", nargs="?", type=Path, help="model checkpoint (for `play`)")
    p.add_argument("--token", default=os.environ.get("LICHESS_TOKEN", ""))
    p.add_argument("--device", default="cpu")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--only-from", default="", help="comma-separated usernames allowed to challenge")
    p.add_argument("--speeds", default="bullet,blitz")
    # On by default: an unsearched policy net misses one-move tactics (see
    # the README's mate-in-one example), and that is a worse failure mode on
    # a live ladder than the extra latency search costs. `--search` is kept,
    # now a no-op, so an existing invocation that passes it does not break;
    # `--no-search` is the actual opt-out, for comparing against the raw
    # policy or if the clock budget turns out too tight for a given machine.
    p.add_argument("--search", action="store_true",
                   help="look ahead with alpha-beta (default; kept for backward compatibility)")
    p.add_argument("--no-search", dest="search", action="store_false",
                   help="play the raw policy move with no lookahead")
    p.set_defaults(search=True)
    p.add_argument("--mcts", action="store_true",
                   help="search with batched MCTS instead of alpha-beta")
    p.add_argument("--book", type=Path, metavar="PATH", help="polyglot opening book (.bin)")
    p.add_argument("--book-best", action="store_true",
                   help="always play the top book move, not a weighted random one")
    p.add_argument("--syzygy", type=Path, metavar="DIR", help="syzygy endgame tablebases")
    p.add_argument("--seek", action="store_true",
                   help="challenge online bots instead of only waiting to be challenged")
    p.add_argument("--seek-band", type=int, default=250,
                   help="only challenge bots within this many rating points (default 250)")
    p.add_argument("--seek-clock", default="60+1",
                   help="time control for outgoing challenges, seconds+increment (default 60+1)")
    p.add_argument("--max-games", type=int, default=1,
                   help="concurrent games; >1 splits the CPU and overruns move budgets")
    p.add_argument("--assume-rating", type=int, default=1500,
                   help="strength prior for picking opponents before the first game "
                        "(Lichess seeds new bots at a meaningless 3000)")
    a = p.parse_args(argv)

    client = LichessClient(a.token)

    if a.command == "whoami":
        print(json.dumps(client.account(), indent=2))
        return 0

    if a.command == "upgrade":
        # Irreversible, and only works on an account with no played games.
        print("This permanently converts the token's account into a BOT account.")
        if input("Type the account name to confirm: ").strip() != client.account()["username"]:
            print("aborted")
            return 1
        client.upgrade_to_bot()
        print("upgraded")
        return 0

    if not a.checkpoint:
        p.error("play requires a checkpoint path")

    engine = load_engine(a.checkpoint, device=a.device, temperature=a.temperature)
    if a.search:
        engine = build_player(engine, "mcts" if a.mcts else "alphabeta")
        if a.mcts and a.max_games > 1:
            p.error("--mcts keeps one search tree, so it plays one game at a time")
    engine = with_book(engine, a.book, a.syzygy, a.book_best)
    allowed = {u.strip() for u in a.only_from.split(",") if u.strip()} or None
    runner = BotRunner(
        client,
        engine,
        allowed_users=allowed,
        speeds=set(a.speeds.split(",")),
        max_games=a.max_games,
        assumed_rating=a.assume_rating,
    )
    if a.seek:
        limit, _, inc = a.seek_clock.partition("+")
        clock = (int(limit), int(inc or 0))
        speed = "bullet" if clock[0] <= 179 else "blitz"
        runner.seeker = Seeker(client, runner.is_idle, speed=speed, clock=clock, band=a.seek_band)
    runner.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
