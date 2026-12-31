"""Step 3: put 2019 LSU on the NFL's scale, to get the point gap to the 2008 Lions.

NFL and college teams never meet, so the only bridge is players who appear in both leagues.
Two estimates are made separately, then checked against the College All-Star Games.

  Talent:     how NFL points depend on who is on the field, applied to LSU's lineup.
  Production: how first-year NFL players perform next to NFL averages, given their college stats and draft slot.

Every number is "points per game against an average NFL team". Run with:  uv run python -m nflcfbsim.link
"""

import json

import numpy as np
import polars as pl

from nflcfbsim import ratings
from nflcfbsim.cfb_players import name_key, player_seasons, scrimmage
from nflcfbsim.ingest import ROOT, load

REFERENCE = ROOT / "data" / "reference"
DRAWS = 2000
STARTER_SHARE = 0.85
EXPERIENCE = [(0, 0), (1, 2), (3, 30)]  # seasons since being drafted
NO_NFL_CAREER = 260  # draft slot used for the stats of players who were never picked
DEFENSE_VALUE = {  # approximate points a defender's play is worth
    "def_sacks": 1.7, "def_interceptions": 4.0, "def_pass_defended": 0.9, "def_fumbles_forced": 2.5,
}
POSITION_GROUP = {
    "DE": "EDGE", "OLB": "EDGE", "DT": "DT", "NT": "DT", "DL": "DT", "ILB": "LB", "LB": "LB", "MLB": "LB",
    "CB": "DB", "S": "DB", "SS": "DB", "FS": "DB", "DB": "DB", "SAF": "DB",
}


def least_squares(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    root = np.ones(len(y)) if w is None else np.sqrt(w)
    return np.linalg.lstsq(x * root[:, None], y * root, rcond=None)[0]


def resample(rng: np.random.Generator, x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Coefficients refitted on DRAWS random resamples, to show how uncertain they are."""
    picks = rng.integers(0, len(y), (DRAWS, len(y)))
    return np.array([least_squares(x[i], y[i], None if w is None else w[i]) for i in picks])


# ---------------------------------------------------------------- draft talent


def draft_values() -> pl.DataFrame:
    """Career value for each pick: what the draft slot promises, and what the career delivered."""
    draft = load("nfl_draft").filter(pl.col("season") >= 1995).with_columns(pl.col("w_av").fill_null(0), key=name_key("player"))
    mature = draft.filter(pl.col("season").is_between(2002, 2017))
    shape = lambda pick: np.c_[np.ones(len(pick)), np.log(pick), np.log(pick) ** 2]
    curve = least_squares(shape(mature["pick"].to_numpy()), mature["w_av"].to_numpy())
    draft = draft.with_columns(slot_value=pl.Series(np.maximum(shape(draft["pick"].to_numpy()) @ curve, 1.0)))
    # Recent players are mid-career, so scale each class up to a finished one.
    done = (pl.col("w_av").sum() / pl.col("slot_value").sum()).over("season")
    return draft.with_columns(
        career_value=pl.when(done > 0.05).then(pl.col("w_av") / done.clip(upper_bound=1.0)).otherwise("slot_value")
    )


def nfl_talent(draft: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per NFL team season: on-field career value by experience group, and the team's rating."""
    snaps = load("nfl_snaps").filter(pl.col("game_type") == "REG")
    games = snaps.group_by("season", "team").agg(games=pl.col("week").n_unique())
    share = (
        snaps.group_by("season", "team", "pfr_player_id")
        .agg(share=(pl.col("offense_pct").fill_null(0) + pl.col("defense_pct").fill_null(0)).sum())
        .join(games, on=["season", "team"]).with_columns(pl.col("share") / pl.col("games"))
    )
    who = draft.filter(pl.col("pfr_player_id").is_not_null()).unique("pfr_player_id")
    share = share.join(who.select("pfr_player_id", drafted="season", value="career_value"), on="pfr_player_id", how="left")
    years = pl.col("season") - pl.col("drafted")
    teams = share.group_by("season", "team").agg(
        [(pl.col("share") * pl.col("value")).filter(years.is_between(a, b)).sum().alias(f"x{i}") for i, (a, b) in enumerate(EXPERIENCE)]
    )
    rated = pl.read_csv(ratings.OUTPUT / "rankings_nfl.csv").select("season", "team", "margin")
    teams = teams.join(rated, on=["season", "team"]).sort("season", "team")
    return teams.select("^x.$").to_numpy(), teams["margin"].to_numpy()


def college_talent(draft: pl.DataFrame) -> pl.DataFrame:
    """Per college team season: draft value on the roster, discounted by how far off the draft was."""
    rosters = load("cfb_rosters").select("season", "team", key=name_key(pl.col("first_name") + pl.col("last_name"))).unique()
    future = rosters.join(draft.select("key", drafted="season", value="slot_value").unique(["key", "drafted"]), on="key")
    wait = pl.col("drafted") - pl.col("season")
    talent = future.filter(wait.is_between(1, 4)).group_by("season", "team").agg(
        talent=(pl.col("value") * pl.lit(0.75).pow(wait - 1)).sum()
    )
    rated = pl.read_csv(ratings.OUTPUT / "rankings_cfb.csv").select("season", "team", "margin")
    keep = pl.col("season").is_between(2005, 2022) & (pl.col("season") != 2020)
    return rated.filter(keep).join(talent, on=["season", "team"], how="left").with_columns(pl.col("talent").fill_null(0))


def lsu_lineup(draft: pl.DataFrame) -> pl.DataFrame:
    lineup = pl.read_csv(REFERENCE / "lsu_2019_lineup.csv")
    people = pl.concat([
        lineup.select("unit", "slot", player="starter", share=pl.lit(STARTER_SHARE)),
        lineup.select("unit", "slot", player="backup", share=pl.lit(1 - STARTER_SHARE)),
    ]).with_columns(key=name_key("player"))
    picks = draft.filter(pl.col("season").is_between(2020, 2023)).select("key", "pick", "slot_value", wait=pl.col("season") - 2019)
    return people.join(picks.unique("key"), on="key", how="left").drop("key")


def talent_estimate(rng: np.random.Generator, draft: pl.DataFrame) -> dict:
    x, y = nfl_talent(draft)
    beta = resample(rng, np.c_[np.ones(len(y)), x], y)
    rookie, average_team = beta[:, 1], beta[:, 1:] @ x.mean(0)
    floor = -average_team  # a team of NFL fringe players: on NFL rosters, but with no draft value

    lsu = lsu_lineup(draft)
    growth, yearly = rng.uniform(0.8, 1.0, DRAWS), rng.uniform(0.7, 0.9, DRAWS)
    drafted = lsu.filter(pl.col("pick").is_not_null())
    value = (drafted["share"] * drafted["slot_value"]).to_numpy() @ (yearly ** (drafted["wait"].to_numpy()[:, None] - 1))
    never = 22 - drafted["share"].sum()

    # College players who never reach the NFL are worse than the NFL's fringe. College results say by how much:
    # LSU-level talent beats talentless teams by far more than the draft value alone explains.
    college = college_talent(draft)
    here = college.filter((pl.col("season") == 2019) & (pl.col("team") == "LSU")).row(0, named=True)
    # The straight-line term helps the curve flatten. The 25 most talented teams are still overrated by about
    # 3.5 points, which moves the final gap by about 1.
    curve = lambda talent: np.c_[np.sqrt(talent), talent]
    known = college["talent"].to_numpy()
    fits = resample(rng, np.c_[np.ones(len(known)), curve(known)], college["margin"].to_numpy())
    lift = fits[:, 1:] @ curve(np.array([here["talent"]]))[0]
    per_slot = np.maximum(lift - rookie * growth * value, 0) / (22 - never)
    # LSU's own undrafted starters were near NFL level, so they carry only part of that penalty.
    penalty = per_slot * never * rng.uniform(0.3, 1.0, DRAWS)
    # LSU also played better than its talent. Part of that is coaching and fit, which it would keep.
    extra = (here["margin"] - fits[:, 0] - lift) * rng.uniform(0.0, 0.5, DRAWS)

    stars = pl.Series(draft.filter(pl.col("pick") <= 44)["slot_value"]).mean() * 22
    return {
        "lsu": floor + rookie * growth * value - penalty + extra,
        "all_stars": floor + rookie * stars,
        "parts": {
            "a team of NFL fringe players": floor, "LSU's drafted players": rookie * growth * value,
            "LSU's players who never made the NFL": -penalty, "LSU playing above its talent": extra,
        },
    }


# ---------------------------------------------------------------- production


def rookies() -> tuple[pl.DataFrame, pl.DataFrame]:
    """First NFL seasons joined to the last college season, plus every college season."""
    college = player_seasons(scrimmage()).with_columns(
        key=name_key("player"),
        air=(pl.col("pass_yards") + 20 * pl.col("pass_tds") - 45 * pl.col("interceptions")) / pl.col("attempts"),
        ground=pl.col("rush_yards") / pl.col("carries"),
    )
    college = college.with_columns(
        air=pl.col("air") - pl.col("air").filter(pl.col("attempts") >= 100).mean().over("season"),
        ground=pl.col("ground") - pl.col("ground").filter(pl.col("carries") >= 80).mean().over("season"),
    )
    nfl = load("nfl_player_seasons").fill_null(0).fill_nan(0).with_columns(dropbacks=pl.col("attempts") + pl.col("sacks_suffered"))
    receiver = pl.col("position").is_in(["WR", "TE"])
    nfl = nfl.with_columns(
        passing=pl.col("passing_epa") - pl.col("dropbacks") * (pl.col("passing_epa").sum() / pl.col("dropbacks").sum()).over("season"),
        rushing=pl.col("rushing_epa") - pl.col("carries") * (pl.col("rushing_epa").sum() / pl.col("carries").sum()).over("season"),
        receiving=pl.col("receiving_epa") - pl.col("targets")
        * (pl.col("receiving_epa").filter(receiver).sum() / pl.col("targets").filter(receiver).sum()).over("season"),
    )
    draft = load("nfl_draft").filter(pl.col("gsis_id").is_not_null()).select(
        "gsis_id", "season", "pick", "pfr_player_id", drafted_as="position", key=name_key("player")
    ).unique("gsis_id")
    first = nfl.join(draft, left_on=["player_id", "season"], right_on=["gsis_id", "season"], how="inner")
    last = college.filter((pl.col("attempts") >= 100) | (pl.col("carries") >= 60)).select(
        "key", pl.col("season") + 1, college_carries="carries", college_attempts="attempts", air="air", ground="ground"
    ).unique(["key", "season"])
    return first.join(last, on=["key", "season"], how="left"), college


def predict(rng, table: pl.DataFrame, total: str, count: str, least: int, college_stat: str | None, targets: list[tuple]) -> np.ndarray:
    """Rookie value per play next to the NFL average, for each (pick, college stat) in targets. Shape: targets x DRAWS."""
    table = table.filter(pl.col(count) >= least)
    if college_stat:
        table = table.filter(pl.col(college_stat).is_finite())
    columns = [np.ones(table.height), np.log(table["pick"].to_numpy())] + ([table[college_stat].to_numpy()] if college_stat else [])
    weight = table[count].to_numpy().astype(float)
    beta = resample(rng, np.column_stack(columns), table[total].to_numpy() / weight, weight)
    return np.array([[1, np.log(p), *rest] for p, *rest in targets]) @ beta.T


def production_estimate(rng: np.random.Generator, draft: pl.DataFrame, penalty: np.ndarray) -> dict:
    first, college = rookies()
    lsu = lsu_lineup(draft).filter(pl.col("share") == STARTER_SHARE).with_columns(pl.col("pick").fill_null(NO_NFL_CAREER))
    mine = college.filter((pl.col("season") == 2019) & (pl.col("drive_team_id") == "99"))
    stat = lambda name, col: mine.filter(pl.col("player") == name)[col].item()
    pick = lambda name: lsu.filter(pl.col("player") == name)["pick"].item()
    burrow, ceh = "Joe Burrow", "Clyde Edwards-Helaire"
    qb, rb = first.filter(pl.col("drafted_as") == "QB"), first.filter(pl.col("drafted_as") == "RB")
    catch = first.filter(pl.col("drafted_as").is_in(["WR", "TE"]))
    star_picks = [(p,) for p in range(1, 45, 4)]  # the kind of players all-star teams were made of

    passing = predict(rng, qb, "passing", "dropbacks", 100, "air", [(pick(burrow), stat(burrow, "air")), (10, 2.0)]) * 34.3
    rushing = predict(rng, rb.filter(pl.col("college_carries") >= 60), "rushing", "carries", 40, "ground",
                      [(pick(ceh), stat(ceh, "ground")), (25, 1.0)]) * 27.6
    routes = lsu.filter(pl.col("slot").is_in(["WR", "TE"]))["pick"].to_list()
    receiving = predict(rng, catch, "receiving", "targets", 25, None, [(p,) for p in routes])
    receiving_stars = predict(rng, catch, "receiving", "targets", 25, None, star_picks)
    skill, skill_stars = [passing[0], rushing[0], receiving.mean(0) * 27], [passing[1], rushing[1], receiving_stars.mean(0) * 27]

    snaps = load("nfl_snaps").filter(pl.col("game_type") == "REG").group_by("season", "pfr_player_id").agg(full_games=pl.col("defense_pct").sum())
    everyone = load("nfl_player_seasons").fill_null(0).with_columns(plays=sum(pl.col(c) * v for c, v in DEFENSE_VALUE.items()))
    ids = load("nfl_draft").filter(pl.col("gsis_id").is_not_null()).select("gsis_id", "pick", "pfr_player_id", drafted="season", role="position").unique("gsis_id")
    defense = (
        everyone.join(ids, left_on="player_id", right_on="gsis_id").join(snaps, on=["season", "pfr_player_id"])
        .with_columns(slot=pl.col("role").replace_strict(POSITION_GROUP, default=None))
        .filter(pl.col("slot").is_not_null() & (pl.col("full_games") >= 3))
        .with_columns(above=pl.col("plays") - pl.col("full_games") * (pl.col("plays").sum() / pl.col("full_games").sum()).over("slot"))
        .filter(pl.col("season") == pl.col("drafted"))
    )
    stops, stops_stars = np.zeros(DRAWS), np.zeros(DRAWS)
    for (slot,), group in lsu.filter(pl.col("unit") == "defense").group_by("slot", maintain_order=True):
        pool = defense.filter(pl.col("slot") == slot)
        stops += predict(rng, pool, "above", "full_games", 3, None, [(p,) for p in group["pick"]]).sum(0)
        stops_stars += predict(rng, pool, "above", "full_games", 3, None, star_picks).mean(0) * group.height
    # Linemen have no stats of their own, so each is taken to lag by as much as the other offensive players.
    line, line_stars = sum(skill) / 6 * 5, sum(skill_stars) / 6 * 5
    return {
        "lsu": sum(skill) + line + stops - penalty,
        "all_stars": sum(skill_stars) + line_stars + stops_stars,
        "parts": {
            "passing": skill[0], "running": skill[1], "receiving": skill[2], "blocking (assumed)": line,
            "defense": stops, "LSU's players who never made the NFL": -penalty,
        },
    }


# ---------------------------------------------------------------- putting it together


def all_star_games() -> tuple[float, float]:
    games = pl.read_csv(REFERENCE / "college_all_star_games.csv")
    level = (games["champion_rating"] - games["nfl_champion_points"] + games["all_star_points"]).to_numpy()
    return float(level.mean()), float(level.std(ddof=1) / np.sqrt(len(level)))


def summary(draws: np.ndarray) -> dict:
    low, high = np.quantile(draws, [0.1, 0.9])
    return {"middle": float(np.median(draws)), "low": float(low), "high": float(high)}


def estimate(seed: int = 2019) -> dict:
    rng = np.random.default_rng(seed)
    draft = draft_values()
    talent = talent_estimate(rng, draft)
    production = production_estimate(rng, draft, -talent["parts"]["LSU's players who never made the NFL"])
    # Neither estimate is clearly better, so half the draws come from each. Teams also miss what their talent
    # predicts, by about 5 points in the NFL; that is part of what we don't know about LSU.
    either = np.where(rng.random(DRAWS) < 0.5, talent["lsu"], production["lsu"])
    lsu = either + rng.normal(0, 5.0, DRAWS)
    lions = pl.read_csv(ratings.OUTPUT / "rankings_nfl.csv").filter((pl.col("season") == 2008) & (pl.col("team") == "DET"))["margin"].item()
    return {"talent": talent, "production": production, "lsu": lsu, "lions": lions, "gap": lsu - lions}


def main() -> None:
    result = estimate()
    real, error = all_star_games()
    report = {
        "lions_2008": result["lions"], "lsu_2019": summary(result["lsu"]), "gap_lsu_minus_lions": summary(result["gap"]),
        "all_star_check": {"real": real, "standard_error": error},
    }
    print("Points per game against an average NFL team (middle, then the range holding 80% of the draws)\n")
    for name in ("talent", "production"):
        print(f"{name.upper()} ESTIMATE")
        for part, draws in result[name]["parts"].items():
            print("  {:38} {middle:+6.1f}   ({low:+.1f} to {high:+.1f})".format(part, **summary(draws)))
        print("  {:38} {middle:+6.1f}   ({low:+.1f} to {high:+.1f})".format("= 2019 LSU", **summary(result[name]["lsu"])))
        print("  {:38} {middle:+6.1f}   ({low:+.1f} to {high:+.1f})\n".format("check: college all-stars", **summary(result[name]["all_stars"])))
        report[name] = {"lsu": summary(result[name]["lsu"]), "all_stars": summary(result[name]["all_stars"]),
                        "parts": {k: summary(v) for k, v in result[name]["parts"].items()}}
    print(f"Real college all-stars, 1960-1976:       {real:+6.1f}   (give or take {error:.1f})")
    print("2019 LSU, both estimates:                {middle:+6.1f}   ({low:+.1f} to {high:+.1f})".format(**report["lsu_2019"]))
    print(f"2008 Lions, measured:                    {result['lions']:+6.1f}")
    print("GAP, LSU minus Lions:                    {middle:+6.1f}   ({low:+.1f} to {high:+.1f})".format(**report["gap_lsu_minus_lions"]))
    (ratings.OUTPUT / "link.json").write_text(json.dumps(report, indent=2))
    np.save(ratings.OUTPUT / "gap_draws.npy", result["gap"])


if __name__ == "__main__":
    main()
