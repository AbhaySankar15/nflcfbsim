"""Checks on the simulator and the 10,000 games. Run the check, matchup and report steps first."""

import json

import numpy as np
import polars as pl
import pytest

from nflcfbsim import teams
from nflcfbsim.engine import S
from nflcfbsim.ingest import BETTING
from nflcfbsim.matchup import GAMES, SEED, Scale, one_game, play_many, real_teams
from nflcfbsim.ratings import OUTPUT
from nflcfbsim.teams import LIONS, LSU


@pytest.fixture(scope="module")
def games():
    return pl.read_parquet(OUTPUT / "games.parquet")


@pytest.fixture(scope="module")
def players():
    return pl.read_parquet(OUTPUT / "players.parquet")


@pytest.fixture(scope="module")
def average_teams():
    return teams.ordinary("Home", 0, 0), teams.ordinary("Away", 0, 0)


def test_every_game_has_a_winner(games):
    assert games.height == GAMES and games.filter(pl.col("lsu") == pl.col("lions")).is_empty()


def test_no_betting_columns_in_the_results(games, players):
    assert not [c for c in games.columns + players.columns if BETTING.search(c)]


def test_player_stats_add_up_to_team_stats(games, players):
    team = players.group_by("game", "team").agg(pl.col("completions", "receptions", "pass_yards", "rec_yards", "pass_tds", "rec_tds", "points").sum())
    for a, b in (("completions", "receptions"), ("pass_yards", "rec_yards"), ("pass_tds", "rec_tds")):
        assert (team[a] == team[b]).all()
    final = pl.concat([games.select("game", team=pl.lit(LSU), final="lsu"), games.select("game", team=pl.lit(LIONS), final="lions")])
    uncredited = final.join(team, on=["game", "team"]).select(pl.col("final") - pl.col("points")).to_series()
    assert (uncredited >= 0).all() and (uncredited % 2 == 0).all()  # only two-point tries and safeties have no scorer


def test_mvp_is_the_top_player_on_either_team(games, players):
    best = players.group_by("game").agg(pl.col("value").max()).join(games, on="game")
    assert np.allclose(best["value"], best["mvp_value"])
    on_losing_team = (pl.col("lsu") > pl.col("lions")) != (pl.col("mvp_team") == LSU)
    assert games.filter(on_losing_team).height > 0


def test_only_that_days_quarterback_plays(players):
    names = [q.name for q in real_teams()[1].quarterbacks]
    assert (players.filter(pl.col("player").is_in(names)).group_by("game").len()["len"] == 1).all()


def test_saved_games_replay_exactly(games):
    pair = real_teams()
    for row in games.sample(25, seed=1).iter_rows(named=True):
        assert one_game(pair, (row["lsu_push"], row["lions_push"]), f"{SEED} game {row['game']}").score == [row["lsu"], row["lions"]]


def test_average_teams_play_like_the_real_2008_nfl(average_teams):
    totals = np.zeros(len(S))
    count = 2000
    for *_, box in play_many(average_teams, [(0.0, 0.0)] * count, list(range(count))):
        totals += np.sum([line[2:] for line in box], axis=0)
    a_game = {s: totals[i] / count / 2 for s, i in S.items()}
    plays = teams.nfl_plays()
    per_team = lambda *kinds: plays.filter(pl.col("kind").is_in(kinds)).height / 512
    assert a_game["attempts"] == pytest.approx(per_team("complete", "incomplete", "interception"), rel=0.05)
    assert a_game["completions"] == pytest.approx(per_team("complete"), rel=0.05)
    assert a_game["carries"] == pytest.approx(per_team("run"), rel=0.05)
    assert a_game["sacked"] == pytest.approx(per_team("sack"), rel=0.1)
    assert a_game["interceptions"] == pytest.approx(per_team("interception"), rel=0.1)
    assert a_game["pass_yards"] == pytest.approx(plays.filter(pl.col("kind") == "complete")["gained"].sum() / 512, rel=0.05)


def test_wanted_scores_are_reached_even_when_lopsided(average_teams):
    wanted = np.array([[22.0, 22.0], [8.0, 23.0], [36.0, 12.0], [27.0, 29.0]])
    each = 1200
    pushes = [p for p in Scale(average_teams, games=800).push(wanted) for _ in range(each)]
    played = play_many(average_teams, pushes, [f"aim {i}" for i in range(len(pushes))], box=False)
    found = np.array([g[:2] for g in played], float).reshape(len(wanted), each, 2).mean(1)
    assert np.abs(found - wanted).max() < 1.5


def test_real_seasons_were_replayed_closely():
    check = json.loads((OUTPUT / "check.json").read_text())
    assert 12 < check["league"]["miss_from_rating"]["simulated"] < 14
    assert 0.95 < check["league"]["points_won_by_per_rating_point"] < 1.05
    assert check["lions"]["simulated_wins"]["average"] < 3 and check["lsu"]["simulated_wins"]["average"] > 12.5
    for team in ("lions", "lsu"):
        assert np.allclose(check[team]["real_points"], check[team]["simulated_points"], atol=1.5)


def test_report_gives_the_real_win_count(games):
    lions = games.filter(pl.col("lions") > pl.col("lsu")).height
    assert f"{lions:,} of {GAMES:,} games" in (OUTPUT / "report.md").read_text()
