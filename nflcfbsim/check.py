"""Is the simulator believable? Replay real 2008 NFL games and both teams' real seasons.

Run with:  uv run python -m nflcfbsim.check
"""

import json

import numpy as np
import polars as pl

from nflcfbsim import teams
from nflcfbsim.engine import S
from nflcfbsim.ingest import load
from nflcfbsim.matchup import Scale, play_many, world
from nflcfbsim.ratings import OUTPUT, SMALL_SCHOOLS

REPLAYS, TRIALS = 200, 800  # enough to pin averages down to about 0.2 points a game
SHOWN = ("attempts", "completions", "pass_yards", "pass_tds", "interceptions_thrown", "carries", "rush_yards", "rush_tds", "receptions", "rec_yards", "rec_tds")


def home_edge(games: pl.DataFrame, home: str, away: str) -> float:
    return float(games.filter(~pl.col("neutral")).select((pl.col(home) - pl.col(away)).mean()).item())


def league_check() -> dict:
    """Every 2008 game between nameless teams with the real ratings."""
    games = load("nfl_games").filter((pl.col("season") == 2008) & (pl.col("game_type") == "REG"))
    split, average, edge = teams.nfl_points(2008), world().league.average_points, home_edge(games, "home_score", "away_score")
    pair = teams.ordinary("Home", 0, 0), teams.ordinary("Away", 0, 0)
    wanted = np.array([
        (average + split[h][0] - split[a][1] + e / 2, average + split[a][0] - split[h][1] - e / 2)
        for h, a, e in games.select("home_team", "away_team", pl.when("neutral").then(0.0).otherwise(edge)).iter_rows()
    ])
    pushes = Scale(pair, games=TRIALS).push(wanted) * 40
    played = np.array([g[:2] for g in play_many(pair, pushes, [f"league {i}" for i in range(len(pushes))], box=False)], float)
    margin, expected = played[:, 0] - played[:, 1], np.tile(wanted[:, 0] - wanted[:, 1], 40)
    real = (games["home_score"] - games["away_score"]).to_numpy() - (wanted[:, 0] - wanted[:, 1])
    slope = float(np.polyfit(expected, margin, 1)[0])
    return {
        "points_a_team": {"real": average, "simulated": float(played.mean())},
        # The ratings were fitted to these same games, which hides some of the real spread. Dividing by games minus teams allows for it.
        "miss_from_rating": {"real 2008": float(np.sqrt((real**2).sum() / (len(real) - 32))), "real, typical season": 12.6, "simulated": float((margin - expected).std())},
        "points_won_by_per_rating_point": slope,
    }


def season(team: teams.Team, wanted: np.ndarray, middle: tuple[float, float]) -> tuple[np.ndarray, dict]:
    """Replay a schedule many times. Returns wins per replay and average season totals per player."""
    pair = team, teams.ordinary("Opponent", 0, 0)
    pushes = Scale(pair, middle=middle, games=TRIALS).push(wanted) * REPLAYS
    played = play_many(pair, pushes, [f"{team.name} replay {i}" for i in range(len(pushes))])
    score = np.array([g[:2] for g in played], float)
    totals: dict = {}
    whole_team = np.zeros((2, len(S)))
    for game in played:
        for side, player, *line in game[3]:
            whole_team[side] += np.array(line, float) / REPLAYS
            if side == 0:
                totals[player] = totals.get(player, 0) + np.array(line, float) / REPLAYS
    wins = (score[:, 0] > score[:, 1]).reshape(REPLAYS, -1).sum(1)
    return wins, {"for": float(score[:, 0].mean()), "against": float(score[:, 1].mean()), "players": totals, "team": {s: whole_team[:, S[s]].tolist() for s in ("pass_yards", "rush_yards", "sacked", "interceptions_thrown")}}


def schedule(games: pl.DataFrame, me: str, split: dict, average: float, edge: float) -> np.ndarray:
    """games: home, away, neutral. Average points for and against in each of this team's games."""
    rows = []
    for home, away, neutral in games.filter((pl.col("home") == me) | (pl.col("away") == me)).select("home", "away", "neutral").iter_rows():
        other, lift = (away, edge / 2) if home == me else (home, -edge / 2)
        lift = 0 if neutral else lift
        rows.append((average + split[me][0] - split[other][1] + lift, average + split[other][0] - split[me][1] - lift))
    return np.array(rows)


def real_totals(mine: pl.DataFrame, against: pl.DataFrame) -> dict:
    count = lambda df, kind: df.filter(pl.col("kind") == kind).height
    gained = lambda df, kind: float(df.filter(pl.col("kind") == kind)["gained"].sum())
    both = lambda f, kind: [f(mine, kind), f(against, kind)]
    return {"pass_yards": both(gained, "complete"), "rush_yards": both(gained, "run"), "sacked": both(count, "sack"), "interceptions_thrown": both(count, "interception")}


def lions_check() -> dict:
    games = load("nfl_games").filter((pl.col("season") == 2008) & (pl.col("game_type") == "REG"))
    effect, leftover = teams.quality_effect()
    team = teams.lions(world().league.field_goal, effect, leftover)
    wanted = schedule(games.select(home="home_team", away="away_team", neutral="neutral"), "DET", teams.nfl_points(2008), world().league.average_points, home_edge(games, "home_score", "away_score"))
    wins, result = season(team, wanted, (-5, 8))
    real = load("nfl_player_seasons").filter((pl.col("season") == 2008) & (pl.col("recent_team") == "DET")).fill_null(0)
    real = {r["player_display_name"]: r for r in real.iter_rows(named=True)}
    names = {"attempts": "attempts", "completions": "completions", "pass_yards": "passing_yards", "pass_tds": "passing_tds", "interceptions_thrown": "passing_interceptions",
             "carries": "carries", "rush_yards": "rushing_yards", "rush_tds": "rushing_tds", "receptions": "receptions", "rec_yards": "receiving_yards", "rec_tds": "receiving_tds",
             "sacks": "def_sacks", "interceptions": "def_interceptions"}
    look = lambda player, stat: real.get(player, {}).get(names[stat], 0)
    plays = teams.nfl_plays()
    totals = real_totals(plays.filter(pl.col("posteam") == "DET"), plays.filter(pl.col("defteam") == "DET"))
    return {"real_record": "0-16", "real_points": [268 / 16, 517 / 16], "real_team": totals, **describe(wins, result, 16, look, ("Dan Orlovsky", "Calvin Johnson", "Kevin Smith", "Shaun McDonald"))}


def lsu_check() -> dict:
    """LSU's own season with its full college style, against college opponents."""
    team = teams.lsu(0.0, world().league.field_goal, style_kept=1.0)
    small = lambda side: pl.when(f"{side}_fbs").then(f"{side}_team").otherwise(pl.lit(SMALL_SCHOOLS)).alias(side)
    games = load("cfb_games").filter(pl.col("season") == 2019).with_columns(small("home"), small("away"))
    split = teams.cfb_points(2019)
    fbs = games.filter(pl.col("home_fbs") & pl.col("away_fbs"))
    average = float((fbs["home_points"].mean() + fbs["away_points"].mean()) / 2)
    wanted = schedule(games, "LSU", split | {SMALL_SCHOOLS: (-15.0, -15.0)}, average, home_edge(fbs, "home_points", "away_points"))
    wins, result = season(team, wanted, (25, 0))
    official = {(p, s): v for p, s, v in load("lsu_2019_totals").select("player", "stat", "value").iter_rows()}
    names = {"attempts": "passingAttempts", "completions": "completions", "pass_yards": "passingYards", "pass_tds": "passingTouchdowns", "carries": "rushingAttempts",
             "rush_yards": "rushingYards", "rush_tds": "rushingTouchdowns", "receptions": "receptions", "rec_yards": "receivingYards", "rec_tds": "receivingTouchdowns"}
    look = lambda player, stat: 6 if stat == "interceptions_thrown" and player == "Joe Burrow" else official.get((player, names.get(stat)), 0)
    mine = games.filter((pl.col("home") == "LSU") | (pl.col("away") == "LSU"))
    scored = mine.select(pl.when(pl.col("home") == "LSU").then("home_points").otherwise("away_points").mean()).item()
    allowed = mine.select(pl.when(pl.col("home") == "LSU").then("away_points").otherwise("home_points").mean()).item()
    plays = teams.cfb_plays()
    ours = pl.col("drive_team_id") == "99"
    totals = real_totals(plays.filter(ours), plays.filter(pl.col("game_id").is_in(plays.filter(ours)["game_id"].unique().to_list()) & ~ours))
    return {"real_record": "15-0", "real_points": [scored, allowed], "real_team": totals,
            **describe(wins, result, 15, look, ("Joe Burrow", "Ja'Marr Chase", "Justin Jefferson", "Clyde Edwards-Helaire"))}


def describe(wins: np.ndarray, result: dict, played: int, look, stars: tuple) -> dict:
    lines = {}
    for name in stars:
        mine = {s: (float(look(name, s) or 0), round(float(result["players"][name][S[s]]), 1)) for s in SHOWN}
        lines[name] = {s: {"real": a, "simulated": b} for s, (a, b) in mine.items() if a >= 1 or b >= 1}
    return {
        "simulated_wins": {"average": float(wins.mean()), "low": int(np.quantile(wins, 0.1)), "high": int(np.quantile(wins, 0.9)), "same_as_real_record": float((wins == (0 if played == 16 else 15)).mean())},
        "simulated_points": [result["for"], result["against"]], "team": result["team"], "players": lines,
    }


def main() -> None:
    report = {"league": league_check(), "lions": lions_check(), "lsu": lsu_check()}
    (OUTPUT / "check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report["league"].items()}, indent=1))
    for team in ("lions", "lsu"):
        r = report[team]
        print(f"\n{team.upper()} (season totals are real/simulated): real {r['real_record']}, simulated wins {r['simulated_wins']}")
        print("  points for/against: real {:.1f}/{:.1f}, simulated {:.1f}/{:.1f}".format(*r["real_points"], *r["simulated_points"]))
        for side, label in enumerate(("own offense", "opponents")):
            print(f"  {label:22}", "  ".join(f"{s} {r['real_team'][s][side]:.0f}/{v[side]:.0f}" for s, v in r["team"].items()))
        for player, stats in r["players"].items():
            print(f"  {player:22}", "  ".join(f"{s} {v['real']:.0f}/{v['simulated']:.0f}" for s, v in stats.items()))


if __name__ == "__main__":
    main()
