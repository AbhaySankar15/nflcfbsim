"""The two real teams as the simulator sees them: who gets the ball, how well they use it, and team style.

How good each team is overall comes from the ratings and the point gap, not from here. A team's raw numbers are
split into quality (what any offense that many points above average looks like) and style (what is left over), and
only style is kept. That way LSU keeps its passing game without its college-sized statistics.
"""

import math
from dataclasses import dataclass, field
from itertools import accumulate

import numpy as np
import polars as pl

from nflcfbsim import ratings
from nflcfbsim.cfb_players import NAME, SCHOOL, scrimmage
from nflcfbsim.ingest import load
from nflcfbsim.league import distance_group, logit

PARTS = ("sack", "interception", "completion", "yards_per_catch", "yards_per_run")  # log-odds, then log of yards
DEFENDERS = {"CB", "S", "FS", "SS", "DB", "DE", "DT", "NT", "DL", "LB", "OLB", "ILB", "MLB"}
COLLEGE_STYLE_KEPT = 0.5  # how much of LSU's style survives the step up; assumed
LSU, LIONS = "2019 LSU", "2008 Lions"


@dataclass
class Pick:
    """Players and their share of the work, for random picks."""

    names: list[str]
    running_total: list[float]

    @classmethod
    def of(cls, shares: dict[str, float]) -> "Pick":
        kept = {n: s for n, s in sorted(shares.items()) if s > 0}  # sorted, so a seed always gives the same game
        return cls(list(kept), list(accumulate(kept.values())))


@dataclass
class Quarterback:
    name: str
    share: float
    change: tuple  # difference from the team's normal sack, interception, completion and yards-per-catch numbers
    scramble: float


@dataclass
class Team:
    name: str
    offense: float  # points a game above an average NFL offense
    defense: float  # points a game an average NFL offense loses against it
    quarterbacks: list[Quarterback]
    targets: Pick
    targets_near_goal: Pick
    hands: dict  # receiver -> (completion log-odds, yards-per-catch multiplier) next to his team's normal
    carries: Pick
    carries_near_goal: Pick
    legs: dict  # runner -> yards-per-run multiplier next to his team's normal
    kicker: str
    kicking: float  # log-odds next to an average kicker
    tacklers: Pick
    sackers: Pick
    interceptors: Pick
    strippers: Pick
    pass_breakers: Pick
    punt_returners: Pick
    kick_returners: Pick
    pass_lean: float = 0.0  # log-odds of passing more than others in the same situation
    offense_style: tuple = field(default=(0.0,) * 5)
    defense_style: tuple = field(default=(0.0,) * 5)


# ---------------------------------------------------------------- points for and against


def points_split(games: pl.DataFrame, home: str, away: str, home_points: str, away_points: str) -> dict[str, tuple[float, float]]:
    """Each team's offense and defense in points a game next to average, allowing for the schedule."""
    scored = np.r_[games[home_points].to_numpy(), games[away_points].to_numpy()].astype(float)
    attack = [f"offense {t}" for t in games[home].to_list() + games[away].to_list()]
    stop = [f"defense {t}" for t in games[away].to_list() + games[home].to_list()]
    # Half a home edge for the home offense, half against the visitors.
    edge = (~games["neutral"]).cast(pl.Float64).to_numpy() / 2
    found, _ = ratings.solve(attack, stop, scored - scored.mean(), np.r_[edge, -edge])
    middle = {s: np.mean([v for k, v in found.items() if k.startswith(s)]) for s in ("offense", "defense")}
    names = set(games[home]) | set(games[away])
    return {t: (found[f"offense {t}"] - middle["offense"], found[f"defense {t}"] - middle["defense"]) for t in names}


def nfl_points(season: int) -> dict[str, tuple[float, float]]:
    games = load("nfl_games").filter((pl.col("season") == season) & (pl.col("game_type") == "REG"))
    return points_split(games, "home_team", "away_team", "home_score", "away_score")


def cfb_points(season: int) -> dict[str, tuple[float, float]]:
    small = lambda side: pl.when(f"{side}_fbs").then(f"{side}_team").otherwise(pl.lit(ratings.SMALL_SCHOOLS)).alias(side)
    games = load("cfb_games").filter(pl.col("season") == season).with_columns(small("home"), small("away")).filter(pl.col("home") != pl.col("away"))
    split = points_split(games, "home", "away", "home_points", "away_points")
    split.pop(ratings.SMALL_SCHOOLS)
    return split


# ---------------------------------------------------------------- quality and style


def parts(sacks, interceptions, completions, throws, catch_yards, runs, run_yards) -> np.ndarray:
    return np.array([
        logit(sacks / (throws + sacks)), logit(interceptions / throws), logit(completions / (throws - interceptions)),
        math.log(catch_yards / completions), math.log(run_yards / runs),
    ])


def quality_effect() -> tuple[np.ndarray, np.ndarray]:
    """What one more point a game does to each part of an NFL offense, from every team season since 1999."""
    stats = load("nfl_player_seasons").filter(pl.col("season_type") == "REG").fill_null(0).group_by("season", team="recent_team").agg(
        pl.col("sacks_suffered", "passing_interceptions", "completions", "attempts", "passing_yards", "carries", "rushing_yards").sum()
    )
    seasons = {s: nfl_points(s) for s in stats["season"].unique()}
    rows, points = [], []
    for season, team, *numbers in stats.sort("season", "team").iter_rows():
        if team in seasons[season]:
            rows.append([season, *parts(*numbers)])
            points.append(seasons[season][team][0])
    table = np.array(rows)
    for season in np.unique(table[:, 0]):
        here = table[:, 0] == season
        table[here, 1:] -= table[here, 1:].mean(0)
    return _per_point(table[:, 1:], np.array(points))


def college_quality_effect(plays: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The same for the college teams of 2019, where good teams stand out in different ways than in the NFL."""
    ids = dict(load("cfb_games").filter((pl.col("season") == 2019) & pl.col("home_fbs")).select("home_id", "home_team").unique("home_id").iter_rows())
    split, rows, points = cfb_points(2019), [], []
    for (team,), mine in plays.group_by("drive_team_id", maintain_order=True):
        if ids.get(team) in split and mine.height > 400:
            rows.append(team_parts(mine))
            points.append(split[ids[team]][0])
    table, points = np.array(rows), np.array(points)
    return _per_point(table - table.mean(0), points - points.mean())


def _per_point(table: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    effect = points @ table / (points @ points)
    return effect, (table - np.outer(points, effect)).std(0)


def style(difference: np.ndarray, effect: np.ndarray, leftover: np.ndarray, kept: float) -> tuple:
    """Take out the part of a team's numbers that simply reflects how good it is."""
    quality = (difference * effect / leftover**2).sum() / (effect**2 / leftover**2).sum()
    return tuple(float(x) for x in kept * (difference - quality * effect))


# ---------------------------------------------------------------- players


def steady(made: float, tries: float, normal: float, trust: float) -> float:
    """A rate pulled towards the team's normal, more so for players with few chances."""
    return (made + trust * normal) / (tries + trust)


def usage(plays: pl.DataFrame) -> dict:
    """plays: kind, passer, target, runner, gained, yl for one team's offense. Returns the player parts of a Team."""
    runs = plays.filter(pl.col("kind") == "run")
    passers = plays.filter(pl.col("kind") != "run")["passer"].unique().drop_nulls().to_list()
    # Interceptions rarely name the intended receiver, so they are left out of catch rates.
    thrown = plays.filter(pl.col("kind").is_in(["complete", "incomplete"]) & pl.col("target").is_not_null() & ~pl.col("target").is_in(passers))
    handoffs = runs.filter(~pl.col("runner").is_in(passers))
    caught = thrown.filter(pl.col("kind") == "complete")
    catch_rate, catch_yards, run_yards = caught.height / thrown.height, caught["gained"].mean(), handoffs["gained"].mean()

    def shares(rows: pl.DataFrame, who: str, near: int) -> tuple[Pick, Pick]:
        rows = rows.filter(pl.col(who).is_not_null())
        overall = {n: c / rows.height for n, c in rows[who].value_counts().iter_rows()}
        close = rows.filter(pl.col("yl") <= near)
        there = dict(close[who].value_counts().iter_rows())
        return Pick.of(overall), Pick.of({n: steady(there.get(n, 0), close.height, s, 15) for n, s in overall.items()})

    targets, targets_near = shares(thrown, "target", 20)
    carries, carries_near = shares(handoffs, "runner", 5)
    hands = {}
    for name in targets.names:
        mine = thrown.filter(pl.col("target") == name)
        good = mine.filter(pl.col("kind") == "complete")
        rate = steady(good.height, mine.height, catch_rate, 40)
        hands[name] = (logit(rate) - logit(catch_rate), steady(good["gained"].sum(), good.height, catch_yards, 25) / catch_yards)
    legs = {}
    for name in carries.names:
        mine = handoffs.filter(pl.col("runner") == name)
        legs[name] = steady(mine["gained"].sum(), mine.height, run_yards, 80) / run_yards
    return {"targets": targets, "targets_near_goal": targets_near, "hands": hands, "carries": carries, "carries_near_goal": carries_near, "legs": legs}


def quarterback(plays: pl.DataFrame, name: str, share: float) -> Quarterback:
    """How one passer differs from his whole team."""
    count = lambda rows, kind: rows.filter(pl.col("kind") == kind).height
    mine, everyone = plays.filter(pl.col("passer") == name), plays.filter(pl.col("passer").is_not_null() & (pl.col("kind") != "run"))
    rates = []
    for bad, out_of, trust in (("sack", mine.height, 150), ("interception", mine.height - count(mine, "sack"), 400)):
        all_of = everyone.height - (0 if bad == "sack" else count(everyone, "sack"))
        normal = count(everyone, bad) / all_of
        rates.append(logit(steady(count(mine, bad), out_of, normal, trust)) - logit(normal))
    catches, normal = count(mine, "complete"), count(everyone, "complete") / (count(everyone, "complete") + count(everyone, "incomplete"))
    rates.append(logit(steady(catches, catches + count(mine, "incomplete"), normal, 150)) - logit(normal))
    yards = lambda rows: rows.filter(pl.col("kind") == "complete")["gained"]
    rates.append(math.log(steady(yards(mine).sum(), catches, yards(everyone).mean(), 100) / yards(everyone).mean()))
    scrambles = plays.filter((pl.col("runner") == name) & (pl.col("kind") == "run")).height
    return Quarterback(name, share, tuple(rates), scrambles / (scrambles + mine.height))


def team_parts(plays: pl.DataFrame) -> np.ndarray:
    count = lambda kind: plays.filter(pl.col("kind") == kind).height
    gained = lambda kind: float(plays.filter(pl.col("kind") == kind)["gained"].sum())
    throws = count("complete") + count("incomplete") + count("interception")
    return parts(count("sack"), count("interception"), count("complete"), throws, gained("complete"), count("run"), gained("run"))


def pass_lean(plays: pl.DataFrame, everyone: pl.DataFrame) -> float:
    """Log-odds of throwing more often than the rest of the league did in the same situations."""
    where = [pl.col("down"), pl.col("togo").map_elements(distance_group, return_dtype=pl.Int64).alias("group"), pl.col("lead").clip(-9, 9) // 9]
    label = lambda df: df.filter(pl.col("down").is_between(1, 4)).select(*where, called=(pl.col("kind") != "run").cast(pl.Float64))
    normal = label(everyone).group_by("down", "group", "lead").agg(normal=pl.col("called").mean().clip(0.03, 0.97))
    mine = label(plays).join(normal, on=["down", "group", "lead"])
    p, called = mine["normal"].to_numpy(), mine["called"].to_numpy()
    lean = 0.0
    for _ in range(10):
        q = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + lean)))
        lean += (called - q).sum() / (q * (1 - q)).sum()
    return float(lean)


def kicking(distances_made: list[int], distances_missed: list[int], field_goal: tuple) -> float:
    """Kicker skill, pulled towards average because a season holds so few kicks."""
    chance = lambda d: 1 / (1 + math.exp(-(field_goal[0] + field_goal[1] * d)))
    p = [chance(d) for d in distances_made + distances_missed]
    return (len(distances_made) - sum(p)) / (sum(x * (1 - x) for x in p) + 1 / 0.4**2)


# ---------------------------------------------------------------- 2008 Lions


def nfl_plays() -> pl.DataFrame:
    df = load("nfl_plays_2008").filter(
        (pl.col("season_type") == "REG") & pl.col("play_type").is_in(["pass", "run"]) & pl.col("down").is_not_null() & (pl.col("two_point_attempt") == 0)
    )
    roster = load("nfl_player_seasons").filter(pl.col("season") == 2008).unique("player_id", maintain_order=True)
    names = dict(roster.select("player_id", "player_display_name").iter_rows())
    # The 2008 data has no receiver on incomplete passes, but the description names him: "incomplete short left to 81-C.Johnson".
    seen = pl.concat([
        df.select("posteam", missed=f"{c}_player_name", missed_id=f"{c}_player_id") for c in ("receiver", "rusher")
    ] + [roster.select(posteam="recent_team", missed="player_name", missed_id="player_id")]).drop_nulls().unique(["posteam", "missed"], keep="first", maintain_order=True)
    df = df.with_columns(missed=pl.col("desc").str.extract(r"incomplete(?: \w+){0,3} to (?:\d+-)?([A-Z][\w']*(?:\.| )\s?[\w'\-]+)")).join(
        seen, on=["posteam", "missed"], how="left"
    ).with_columns(receiver_player_id=pl.coalesce("receiver_player_id", "missed_id"), receiver_player_name=pl.coalesce("receiver_player_name", "missed"))
    person = lambda c: pl.col(f"{c}_player_id").replace_strict(names, default=pl.col(f"{c}_player_name"))
    kind = (
        pl.when(pl.col("sack") == 1).then(pl.lit("sack")).when(pl.col("interception") == 1).then(pl.lit("interception"))
        .when(pl.col("complete_pass") == 1).then(pl.lit("complete")).when(pl.col("play_type") == "pass").then(pl.lit("incomplete"))
        .otherwise(pl.lit("run"))
    )
    return df.select(
        "game_id", "posteam", "defteam", "down", "qb_scramble", kind=kind, passer=person("passer"), target=person("receiver"), runner=person("rusher"),
        gained=pl.col("yards_gained").fill_null(0), togo=pl.col("ydstogo").cast(pl.Int64), yl=pl.col("yardline_100"),
        lead=pl.col("score_differential").fill_null(0).cast(pl.Int64), touchdown=(pl.col("touchdown") == 1) & (pl.col("td_team") == pl.col("posteam")),
    )


def lions(field_goal: tuple, effect: np.ndarray, leftover: np.ndarray) -> Team:
    everyone = nfl_plays()
    mine, against = everyone.filter(pl.col("posteam") == "DET"), everyone.filter(pl.col("defteam") == "DET")
    normal = team_parts(everyone)
    offense, defense = nfl_points(2008)["DET"]
    people = load("nfl_player_seasons").filter((pl.col("season") == 2008) & (pl.col("recent_team") == "DET")).fill_null(0)
    # Special teams tackles are in these totals too, so only players who play defense are kept.
    by = lambda e: Pick.of(dict(people.filter(pl.col("position").is_in(DEFENDERS)).select("player_display_name", e.alias("n")).iter_rows()))
    returns = lambda c: Pick.of(dict(people.select("player_display_name", c).iter_rows()))
    kicks = load("nfl_plays_2008").filter((pl.col("season_type") == "REG") & (pl.col("play_type") == "field_goal") & (pl.col("posteam") == "DET"))
    good = pl.col("field_goal_result") == "made"
    distance = pl.col("yardline_100") + 17
    passers = {"Dan Orlovsky": 255, "Jon Kitna": 120, "Daunte Culpepper": 115}
    return Team(
        LIONS, offense, defense, [quarterback(mine, n, a / sum(passers.values())) for n, a in passers.items()], **usage(mine),
        kicker="Jason Hanson", kicking=kicking(kicks.filter(good).select(distance).to_series().to_list(), kicks.filter(~good).select(distance).to_series().to_list(), field_goal),
        tacklers=by(pl.col("def_tackles_solo") + pl.col("def_tackles_with_assist") + pl.col("def_tackle_assists")),
        sackers=by(pl.col("def_sacks")), interceptors=by(pl.col("def_interceptions") + 0.1 * pl.col("def_pass_defended")),
        strippers=by(pl.col("def_fumbles_forced")), pass_breakers=by(pl.col("def_pass_defended")),
        punt_returners=returns("punt_returns"), kick_returners=returns("kickoff_returns"),
        pass_lean=pass_lean(mine, everyone), offense_style=style(team_parts(mine) - normal, effect, leftover, 1.0),
        defense_style=style(team_parts(against) - normal, effect, leftover, 1.0),
    )


# ---------------------------------------------------------------- 2019 LSU


def cfb_plays() -> pl.DataFrame:
    raw = load("cfb_plays").filter(pl.col("season") == 2019)
    games = load("cfb_games").filter(pl.col("season") == 2019).select("game_id", "home_id")
    df = scrimmage(raw).join(games, on="game_id", how="left")
    text = pl.col("text")
    # The score is recorded after the play, which is close enough to tell who was well ahead.
    lead = pl.when(pl.col("drive_team_id") == pl.col("home_id")).then(1).otherwise(-1) * (pl.col("home_score") - pl.col("away_score"))
    jr = pl.col("missed").replace_strict({"Terrace Marshall": "Terrace Marshall Jr.", "John Emery": "John Emery Jr."}, default=pl.col("missed"))
    return (
        df.with_columns(missed=text.str.extract(rf"pass incomplete to {NAME}{SCHOOL}(?:\s*[.,(]|$|, broken| broken)"))
        .with_columns(target=pl.coalesce("receiver", jr), lead=lead.fill_null(0), togo=pl.col("distance").cast(pl.Int64).fill_null(10), yl=pl.col("yards_to_goal").fill_null(50))
    )


def lsu(rating: float, field_goal: tuple, style_kept: float = COLLEGE_STYLE_KEPT) -> Team:
    """rating: LSU's points a game against an average NFL team, from the link step."""
    everyone = cfb_plays()
    games = everyone.filter(pl.col("drive_team_id") == "99")["game_id"].unique().to_list()
    mine = everyone.filter(pl.col("drive_team_id") == "99")
    against = everyone.filter(pl.col("game_id").is_in(games) & (pl.col("drive_team_id") != "99"))
    normal = team_parts(everyone)

    effect, leftover = college_quality_effect(everyone)

    # LSU's offense was further above average than its defense. NFL teams sit closer together, so that lean shrinks.
    college, pro = cfb_points(2019), nfl_points(2008)
    spread = lambda split: np.std([o + d for o, d in split.values()])
    lean = (college["LSU"][0] - college["LSU"][1]) * spread(pro) / spread(college)

    official = load("lsu_2019_totals")
    lsu_players = load("cfb_rosters").filter((pl.col("season") == 2019) & (pl.col("team") == "LSU")).with_columns(name=pl.col("first_name") + " " + pl.col("last_name"))
    others = set(lsu_players.filter(~pl.col("position").is_in(DEFENDERS))["name"])
    def by(stat: str, *more: tuple[str, float]) -> Pick:
        total: dict[str, float] = {}
        for name, weight in ((stat, 1.0), *more):
            for player, value in official.filter((pl.col("group") == "Defense") & (pl.col("stat") == name)).select("player", "value").iter_rows():
                if player not in others:
                    total[player] = total.get(player, 0) + weight * (value or 0)
        return Pick.of(total)

    raw = load("cfb_plays").filter(pl.col("game_id").is_in(games))
    kicks = raw.filter(pl.col("text").str.starts_with("Cade York") & pl.col("type").str.contains("Field Goal")).with_columns(
        d=pl.col("text").str.extract(r"(\d+) (?i:yd)").cast(pl.Int64), good=pl.col("type") == "Field Goal Good"
    ).filter(pl.col("d").is_not_null())
    def returners(kind: str) -> Pick:
        who = raw.filter(pl.col("type").str.starts_with(kind))["text"].str.extract(rf", {NAME} returns? for|{NAME} \d+ (?i:yd) {kind} return").drop_nulls()
        known = {n.replace(" Jr.", "") for n in lsu_players["name"]}
        return Pick.of({n: c for n, c in who.value_counts().iter_rows() if n.replace(" Jr.", "") in known})

    burrow = quarterback(mine, "Joe Burrow", 1.0)
    return Team(
        LSU, rating / 2 + lean / 2, rating / 2 - lean / 2, [burrow], **usage(mine),
        kicker="Cade York", kicking=kicking(kicks.filter("good")["d"].to_list(), kicks.filter(~pl.col("good"))["d"].to_list(), field_goal),
        tacklers=by("totalTackles"), sackers=by("sacks"), interceptors=by("interceptions", ("passesDefended", 0.1)),
        strippers=by("fumblesForced"), pass_breakers=by("passesDefended"),
        punt_returners=returners("Punt"), kick_returners=returners("Kickoff"),
        pass_lean=style_kept * pass_lean(mine, everyone),
        offense_style=style(team_parts(mine) - normal, effect, leftover, style_kept),
        defense_style=style(team_parts(against) - normal, effect, leftover, style_kept),
    )


def ordinary(name: str, offense: float, defense: float) -> Team:
    """A nameless NFL team, used as the opponent when checking the simulator."""
    unit = lambda role: Pick.of({f"{name} {role}": 1.0})
    return Team(
        name, offense, defense, [Quarterback(f"{name} QB", 1.0, (0.0,) * 4, 0.035)], unit("receiver"), unit("receiver"), {f"{name} receiver": (0.0, 1.0)},
        unit("runner"), unit("runner"), {f"{name} runner": 1.0}, f"{name} kicker", 0.0, *[unit("defender")] * 5, *[unit("returner")] * 2,
    )
