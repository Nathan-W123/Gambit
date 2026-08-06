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
import sys
import threading
from pathlib import Path

import chess
import requests

from ..engine import PolicyEngine, budget_ms
from ..search import SearchEngine

BASE_URL = "https://lichess.org"
STANDARD_VARIANTS = {"standard", "fromPosition"}
DEFAULT_SPEEDS = {"bullet", "blitz"}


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


class BotRunner:
    def __init__(
        self,
        client: LichessClient,
        engine: PolicyEngine,
        allowed_users: set[str] | None = None,
        speeds: set[str] | None = None,
    ):
        self.client = client
        self.engine = engine
        self.allowed_users = {u.lower() for u in allowed_users} if allowed_users else None
        self.speeds = speeds or DEFAULT_SPEEDS
        self.account_id = client.account()["id"].lower()
        print(f"playing as {self.account_id}")

    def should_accept(self, challenge: dict) -> tuple[bool, str]:
        if challenge.get("variant", {}).get("key") not in STANDARD_VARIANTS:
            return False, "variant"
        if challenge.get("speed") not in self.speeds:
            return False, "timeControl"
        challenger = challenge.get("challenger", {}).get("id", "").lower()
        if self.allowed_users is not None and challenger not in self.allowed_users:
            return False, "generic"
        return True, ""

    def run(self) -> None:
        print("waiting for challenges (ctrl-c to stop)")
        for event in self.client.stream_events():
            kind = event.get("type")
            if kind == "challenge":
                challenge = event["challenge"]
                ok, reason = self.should_accept(challenge)
                who = challenge.get("challenger", {}).get("name", "?")
                if ok:
                    print(f"accepting {challenge['id']} from {who}")
                    self.client.accept_challenge(challenge["id"])
                else:
                    print(f"declining {challenge['id']} from {who} ({reason})")
                    self.client.decline_challenge(challenge["id"], reason)
            elif kind == "gameStart":
                game_id = event["game"]["id"]
                threading.Thread(target=self._play_game, args=(game_id,), daemon=True).start()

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
                if isinstance(self.engine, SearchEngine):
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


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["play", "upgrade", "whoami"])
    p.add_argument("checkpoint", nargs="?", type=Path, help="model checkpoint (for `play`)")
    p.add_argument("--token", default=os.environ.get("LICHESS_TOKEN", ""))
    p.add_argument("--device", default="cpu")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--only-from", default="", help="comma-separated usernames allowed to challenge")
    p.add_argument("--speeds", default="bullet,blitz")
    p.add_argument("--search", action="store_true",
                   help="look ahead with alpha-beta, spending the clock allowance per move")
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

    engine = PolicyEngine.from_checkpoint(a.checkpoint, device=a.device, temperature=a.temperature)
    if a.search:
        engine = SearchEngine(engine)
    allowed = {u.strip() for u in a.only_from.split(",") if u.strip()} or None
    runner = BotRunner(client, engine, allowed_users=allowed, speeds=set(a.speeds.split(",")))
    runner.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
