"""Step 4: play 2019 LSU against the 2008 Lions many times over.

Run with:  uv run python -m nflcfbsim.matchup
"""

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache

import numpy as np
import polars as pl

from nflcfbsim import teams
from nflcfbsim.engine import STATS, Game
from nflcfbsim.league import NFL2008, measure
from nflcfbsim.ratings import OUTPUT
from nflcfbsim.teams import Team

GAMES, SEED = 10_000, 2019
WORKERS = int(os.environ.get("WORKERS", max(1, (os.cpu_count() or 2) - 2)))


@dataclass
class World:
    """Everything a worker needs to play games."""

    league: NFL2008
    effect: tuple


@cache
def world() -> World:
    return World(measure(), tuple(float(x) for x in teams.quality_effect()[0]))


def one_game(pair: tuple[Team, Team], push: tuple[float, float], seed, **keep: bool) -> Game:
    return Game(world().league, world().effect, pair, push, seed, **keep).play()


def _batch(job: tuple) -> list:
    pair, pushes, seeds, box = job
    out = []
    for push, seed in zip(pushes, seeds):
        g = one_game(pair, push, seed, keep_box=box)
        out.append((*g.score, g.overtimes, [(t, p, *line) for (t, p), line in g.box.items()] if box else None))
    return out


def play_many(pair: tuple[Team, Team], pushes: list, seeds: list, box: bool = True) -> list:
    """Results in order, whatever the number of workers: each game depends only on its own seed."""
    size = max(1, len(pushes) // (WORKERS * 4))
    jobs = [(pair, pushes[i : i + size], seeds[i : i + size], box) for i in range(0, len(pushes), size)]
    with ProcessPoolExecutor(WORKERS) as pool:
        return [game for batch in pool.map(_batch, jobs) for game in batch]


class Scale:
    """Turns the points each team should average into the push the engine needs, measured by playing trial games.

    Points are fitted on a bent scale (straight above about 10 points, stretched below) because a bad offense's
    scoring levels off near zero. On that scale the curve keeps rising, so there is always one answer.
    """

    BEND, LEAST, FURTHEST = 8.0, 3.0, 45.0

    def __init__(self, pair: tuple[Team, Team], reach: float = 20, middle: tuple[float, float] = (0, 0), games: int = 2500):
        steps = np.linspace(-reach, reach, 5)
        grid = [(middle[0] + a, middle[1] + b) for a in steps for b in steps]
        pushes = [p for p in grid for _ in range(games)]
        played = play_many(pair, pushes, [f"scale {i % games}" for i in range(len(pushes))], box=False)
        points = np.array([g[:2] for g in played], float).reshape(len(grid), games, 2).mean(1)
        self.middle, self.reach = np.array(middle, float), reach
        self.fit = np.linalg.lstsq(self._shape(np.array(grid, float)), self._bent(points), rcond=None)[0]

    def _bent(self, points: np.ndarray) -> np.ndarray:
        return self.BEND * np.log(np.expm1(np.maximum(points, self.LEAST) / self.BEND))

    def _shape(self, push: np.ndarray) -> np.ndarray:
        x, y = ((push - self.middle) / self.reach).T
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)

    def push(self, wanted: np.ndarray) -> list[tuple[float, float]]:
        """wanted: average points for each team, one row per game."""
        wanted = self._bent(np.atleast_2d(wanted).astype(float))
        at = np.tile(self.middle, (len(wanted), 1))
        for _ in range(30):
            miss = self._shape(at) @ self.fit - wanted
            slope = np.stack([(self._shape(at + d) - self._shape(at - d)) @ self.fit / 0.02 for d in np.array([[0.01, 0], [0, 0.01]])], -1)
            at = np.clip(at - np.linalg.solve(slope, miss[..., None])[..., 0], -self.FURTHEST, self.FURTHEST)
        return [tuple(p) for p in at.tolist()]


def real_teams() -> tuple[Team, Team]:
    """LSU at the middle of its estimated range, and the Lions."""
    field_goal, (effect, leftover) = world().league.field_goal, teams.quality_effect()
    lions = teams.lions(field_goal, effect, leftover)
    middle = float(np.median(np.load(OUTPUT / "gap_draws.npy"))) + lions.offense + lions.defense
    return teams.lsu(middle, field_goal), lions


def wanted_points(lsu: Team, lions: Team, gaps: np.ndarray) -> np.ndarray:
    """Average points for (LSU, Lions) at each gap. A better LSU is taken to be better on both sides of the ball."""
    change = gaps - (lsu.offense + lsu.defense - lions.offense - lions.defense)
    average = world().league.average_points
    return np.c_[average + lsu.offense - lions.defense + change / 2, average + lions.offense - lsu.defense - change / 2]


def tables(played: list, pair: tuple[Team, Team], gaps: np.ndarray) -> tuple[pl.DataFrame, pl.DataFrame]:
    names = [t.name for t in pair]
    games = pl.DataFrame({
        "game": range(1, len(played) + 1), "gap": gaps, "lsu": [g[0] for g in played], "lions": [g[1] for g in played], "overtimes": [g[2] for g in played],
    })
    rows = [(i, names[t], p, *line) for i, g in enumerate(played, 1) for t, p, *line in g[3]]
    players = pl.DataFrame(rows, schema=["game", "team", "player", *STATS], orient="row", infer_schema_length=None)
    return games, players


def add_mvp(games: pl.DataFrame, players: pl.DataFrame) -> pl.DataFrame:
    """The player on either team who added the most expected points."""
    best = players.sort("value", "player", descending=[True, False]).group_by("game", maintain_order=True).first()
    return games.join(best.select("game", mvp="player", mvp_team="team", mvp_value="value"), on="game", how="left").sort("game")


def main() -> None:
    pair = real_teams()
    scale = Scale(pair)
    draws = np.load(OUTPUT / "gap_draws.npy")
    gaps = np.resize(draws, GAMES)  # every draw is used equally often
    seeds = [f"{SEED} game {i}" for i in range(1, GAMES + 1)]
    pushes = scale.push(wanted_points(*pair, gaps))
    games, players = tables(play_many(pair, pushes, seeds), pair, gaps)
    games = add_mvp(games, players).with_columns(lsu_push=pl.Series([p[0] for p in pushes]), lions_push=pl.Series([p[1] for p in pushes]))
    games.write_parquet(OUTPUT / "games.parquet")
    players.write_parquet(OUTPUT / "players.parquet")

    # The same 10,000 games with the gap held at the middle and at each end of its likely range.
    held = {}
    for label, share in (("low", 0.1), ("middle", 0.5), ("high", 0.9)):
        gap = float(np.quantile(draws, share))
        played = play_many(pair, scale.push(wanted_points(*pair, np.array([gap]))) * GAMES, seeds, box=False)
        held[label] = {"end": label, "gap": gap, "lsu_wins": sum(g[0] > g[1] for g in played), "games": GAMES}
    pl.DataFrame(list(held.values())).write_csv(OUTPUT / "gap_ends.csv")
    wins = games.filter(pl.col("lsu") > pl.col("lions")).height
    print(f"{GAMES:,} games: {teams.LSU} won {wins:,}, {teams.LIONS} won {GAMES - wins:,}")


if __name__ == "__main__":
    main()
