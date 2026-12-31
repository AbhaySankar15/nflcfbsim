"""Checks on real data. Run the ingest, ratings and link steps first."""

import math

import numpy as np
import polars as pl
import pytest

from nflcfbsim import link, ratings
from nflcfbsim.cfb_players import name_key, player_seasons, scrimmage
from nflcfbsim.ingest import BETTING, CLEAN, TABLES, drop_betting, load


@pytest.mark.parametrize("table", [t.__name__ for t in TABLES])
def test_no_betting_columns_are_saved(table):
    assert not [c for c in pl.scan_parquet(CLEAN / f"{table}.parquet").collect_schema() if BETTING.search(c)]


def test_known_betting_columns_are_recognised():
    known = ["spread_line", "total_line", "home_moneyline", "under_odds", "vegas_wp", "vegas_home_wpa", "away_spread_odds"]
    kept = ["yardline_100", "yards_to_goal", "epa", "wp", "home_score"]
    assert drop_betting(pl.DataFrame({c: [0] for c in known + kept})).columns == kept


@pytest.fixture(scope="module")
def lsu():
    plays = load("cfb_plays").filter((pl.col("season") == 2019) & (pl.col("drive_team_id") == "99"))
    return player_seasons(scrimmage(plays))


@pytest.mark.parametrize("group, ours, espn", [
    ("Passing", "completions", "completions"), ("Passing", "pass_yards", "passingYards"),
    ("Passing", "pass_tds", "passingTouchdowns"), ("Passing", "interceptions", "interceptions"),
    ("Rushing", "rush_tds", "rushingTouchdowns"), ("Receiving", "receptions", "receptions"),
    ("Receiving", "rec_yards", "receivingYards"), ("Receiving", "rec_tds", "receivingTouchdowns"),
])
def test_lsu_players_match_espn_totals(lsu, group, ours, espn):
    official = load("lsu_2019_totals").filter((pl.col("group") == group) & (pl.col("stat") == espn))
    mine = lsu.select(ours, key=name_key("player"))  # one source writes Jr., the other leaves it off
    both = official.with_columns(key=name_key("player")).join(mine, on="key", how="left").with_columns(pl.col(ours).fill_null(0))
    wrong = both.filter((pl.col(ours) - pl.col("value")).abs() > 0.02 * pl.col("value") + 1)
    assert wrong.select("player", "value", ours).rows() == []


def test_the_two_teams_have_their_real_records():
    nfl, cfb = (pl.read_csv(ratings.OUTPUT / f"rankings_{n}.csv") for n in ("nfl", "cfb"))
    lions = nfl.filter((pl.col("season") == 2008) & (pl.col("team") == "DET")).row(0, named=True)
    champs = cfb.filter((pl.col("season") == 2019) & (pl.col("team") == "LSU")).row(0, named=True)
    assert (lions["wins"], lions["losses"]) == (0, 16)
    assert (champs["wins"], champs["losses"]) == (15, 0)
    assert champs["average_rank"] == cfb["average_rank"].min()


def test_ratings_recover_known_strengths():
    rng, strength = np.random.default_rng(1), {"a": 10.0, "b": 0.0, "c": -10.0}
    pairs = [(h, a) for h in strength for a in strength if h != a] * 200
    margin = np.array([strength[h] - strength[a] + 3 + rng.normal(0, 5) for h, a in pairs])
    found, edge = ratings.solve([h for h, _ in pairs], [a for _, a in pairs], margin, np.ones(len(pairs)))
    assert all(math.isclose(found[t], s, abs_tol=0.6) for t, s in strength.items()) and math.isclose(edge, 3, abs_tol=0.6)


def test_whole_lsu_lineup_is_accounted_for():
    lineup = link.lsu_lineup(link.draft_values())
    assert math.isclose(lineup["share"].sum(), 22) and lineup["player"].n_unique() == 44
    assert lineup.filter(pl.col("player") == "Joe Burrow")["pick"].item() == 1


def test_both_estimates_match_the_college_all_star_games():
    result = link.estimate()
    real, error = link.all_star_games()
    for name in ("talent", "production"):
        assert abs(np.median(result[name]["all_stars"]) - real) < 2 * error
