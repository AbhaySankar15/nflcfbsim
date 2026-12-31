"""Step 2: rate every team against its own season on four measures, using scores and plays only.

Run with:  uv run python -m nflcfbsim.ratings
"""

import math
from dataclasses import dataclass

import numpy as np
import polars as pl

from nflcfbsim.ingest import ROOT, load

OUTPUT = ROOT / "output"
SMALL_SCHOOLS = "(non-FBS)"  # every opponent below the top division is treated as one team


@dataclass
class League:
    name: str
    blowout_cap: float  # margins beyond this count no further in the capped rating
    noise: float  # how far single games land from a scores-only rating, in points
    best_first: bool


NFL = League("nfl", 21, 12.6, best_first=False)
CFB = League("cfb", 28, 15.0, best_first=True)


def solve(home: list[str], away: list[str], result: np.ndarray, at_home: np.ndarray) -> tuple[dict[str, float], float]:
    """Least-squares ratings where the average team is 0. Returns the ratings and the home edge."""
    teams = sorted(set(home) | set(away))
    index = {t: i for i, t in enumerate(teams)}
    x = np.zeros((len(home) + 1, len(teams) + 1))
    rows = np.arange(len(home))
    x[rows, [index[t] for t in home]] += 1
    x[rows, [index[t] for t in away]] -= 1
    x[rows, -1] = at_home
    x[-1, [i for t, i in index.items() if t != SMALL_SCHOOLS]] = 1
    beta = np.linalg.lstsq(x, np.append(result, 0.0), rcond=None)[0]
    return {t: float(beta[i]) for t, i in index.items()}, float(beta[-1])


def chance_of_wins(win_probabilities: list[float]) -> np.ndarray:
    """Probability of each possible win total, given independent game win chances."""
    total = np.ones(1)
    for p in win_probabilities:
        total = np.convolve(total, [1 - p, p])
    return total


def rate_season(games: pl.DataFrame, league: League) -> list[dict]:
    """games: home, away, margin, neutral, efficiency (home minus away, may be null)."""
    home, away = games["home"].to_list(), games["away"].to_list()
    margin, at_home = games["margin"].to_numpy(), (~games["neutral"]).cast(pl.Float64).to_numpy()
    raw, edge = solve(home, away, margin, at_home)
    capped, _ = solve(home, away, margin.clip(-league.blowout_cap, league.blowout_cap), at_home)
    known = games.filter(pl.col("efficiency").is_not_null())
    efficiency, _ = solve(
        known["home"].to_list(), known["away"].to_list(), known["efficiency"].to_numpy(),
        (~known["neutral"]).cast(pl.Float64).to_numpy(),
    )
    plays_seen = pl.concat([known["home"], known["away"]]).value_counts()
    plays_seen = dict(zip(plays_seen[:, 0], plays_seen[:, 1]))

    ordered = np.sort([v for t, v in raw.items() if t != SMALL_SCHOOLS])
    yardstick = ordered[-10:].mean() if league.best_first else ordered[:10].mean()
    out = []
    for team in raw:
        if team == SMALL_SCHOOLS:
            continue
        chances, wins, losses = [], 0, 0
        for h, a, m, where in zip(home, away, margin, at_home):
            if team not in (h, a):
                continue
            sign, opponent = (1, a) if team == h else (-1, h)
            expected = yardstick - raw[opponent] + sign * where * edge
            chances.append(0.5 * (1 + math.erf(expected / league.noise / math.sqrt(2))))
            wins += sign * m > 0
            losses += sign * m < 0
        if len(chances) < 9:
            continue
        spread = chance_of_wins(chances)
        out.append({
            "team": team, "wins": wins, "losses": losses, "margin": raw[team], "capped": capped[team],
            "efficiency": efficiency.get(team) if plays_seen.get(team, 0) >= 9 else None,
            # chance that a typical top-10 (or bottom-10) team does at least this well (or badly)
            "record": float(spread[wins:].sum() if league.best_first else spread[: wins + 1].sum()),
        })
    return out


def nfl_game_table() -> pl.DataFrame:
    weeks = load("nfl_team_weeks").filter(pl.col("season_type") == "REG").select(
        pl.col("season", "week").cast(pl.Int64), "team",
        ((pl.col("passing_epa").fill_null(0) + pl.col("rushing_epa").fill_null(0))
         / (pl.col("attempts") + pl.col("carries") + pl.col("sacks_suffered"))).alias("epa"),
    )
    games = load("nfl_games").filter(pl.col("game_type") == "REG")
    for side in ("home", "away"):
        games = games.join(
            weeks.rename({"team": f"{side}_team", "epa": f"{side}_epa"}), on=["season", "week", f"{side}_team"], how="left"
        )
    return games.select(
        "season", pl.col("home_team").alias("home"), pl.col("away_team").alias("away"), "neutral",
        (pl.col("home_score") - pl.col("away_score")).alias("margin"),
        (pl.col("home_epa") - pl.col("away_epa")).alias("efficiency"),
    )


def cfb_game_table() -> pl.DataFrame:
    scrimmage = pl.col("type").str.contains("(?i)rush|pass|sack|interception") & pl.col("down").is_between(1, 4)
    close = (pl.col("home_score") - pl.col("away_score")).abs() <= 28
    yards = (
        load("cfb_plays").filter(scrimmage & close & pl.col("yards").is_between(-40, 99))
        .group_by("game_id", "drive_team_id").agg(pl.len().alias("n"), pl.col("yards").mean().alias("ypp"))
        .filter(pl.col("n") >= 15).select("game_id", "drive_team_id", "ypp")
    )
    games = load("cfb_games")
    for side in ("home", "away"):
        games = games.join(
            yards.rename({"drive_team_id": f"{side}_id", "ypp": f"{side}_ypp"}), on=["game_id", f"{side}_id"], how="left"
        ).with_columns(pl.when(f"{side}_fbs").then(f"{side}_team").otherwise(pl.lit(SMALL_SCHOOLS)).alias(side))
    return games.filter(pl.col("home") != pl.col("away")).select(
        "season", "home", "away", "neutral", (pl.col("home_points") - pl.col("away_points")).alias("margin"),
        (pl.col("home_ypp") - pl.col("away_ypp")).alias("efficiency"),
    )


def rank(games: pl.DataFrame, league: League, skip: tuple[int, ...] = ()) -> pl.DataFrame:
    rows = [{"season": s, **r} for (s,), g in games.sort("season").group_by("season", maintain_order=True) for r in rate_season(g, league)]
    df = pl.DataFrame(rows, infer_schema_length=None)
    # Only seasons with play data can be ranked on all four measures.
    ranked = df.filter(pl.col("efficiency").is_not_null() & ~pl.col("season").is_in(list(skip)))
    ranked = ranked.with_columns(
        *[pl.col(c).rank("min", descending=league.best_first).alias(f"{c}_rank") for c in ("margin", "capped", "efficiency")],
        pl.col("record").rank("min").alias("record_rank"),
    ).with_columns(pl.mean_horizontal("margin_rank", "capped_rank", "efficiency_rank", "record_rank").alias("average_rank"))
    return df.join(ranked.select("season", "team", pl.col("^.*_rank$")), on=["season", "team"], how="left").sort("average_rank", nulls_last=True)


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    # 2020 is left out of the college ranking: its major conferences only met in bowl games.
    for league, games, skip in ((NFL, nfl_game_table(), ()), (CFB, cfb_game_table(), (2020,))):
        table = rank(games, league, skip)
        table.write_csv(OUTPUT / f"rankings_{league.name}.csv", float_precision=3)
        with pl.Config(tbl_cols=-1, tbl_width_chars=200, float_precision=2, tbl_hide_dataframe_shape=True):
            print(league.name, table.select(pl.col("average_rank").is_not_null().sum()).item(), "team seasons ranked")
            print(table.head(8).select("season", "team", "wins", "losses", "margin", pl.col("^.*_rank$")))


if __name__ == "__main__":
    main()
