"""How NFL football was played in 2008, measured from every regular-season play.

The simulator draws from these tables: what teams call, how plays turn out, how much clock they use, and what a
field position is worth. They describe an average team; nflcfbsim.teams describes how the two real teams differ.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import polars as pl

from nflcfbsim.ingest import load

FEW = 25  # a situation with fewer real plays than this borrows from a broader one


def logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def distance_group(togo: int) -> int:
    return 0 if togo <= 1 else 1 if togo <= 3 else 2 if togo <= 6 else 3 if togo <= 10 else 4


def zone(yards_to_goal: int) -> int:
    return 0 if yards_to_goal <= 5 else 1 if yards_to_goal <= 10 else 2 if yards_to_goal <= 20 else 3 if yards_to_goal <= 40 else 4


def kick_zone(yards_to_goal: int) -> int:
    return next(i for i, edge in enumerate((5, 20, 33, 38, 50, 60, 100)) if yards_to_goal <= edge)


def situation(second_half: bool, clock: float, lead: int) -> str:
    """How score and time change the way a team plays. The clock is seconds left in the half."""
    if not second_half:
        return "hurry" if clock <= 120 else "normal"
    if clock <= 300:
        return "hurry" if lead < 0 or (lead == 0 and clock <= 120) else "burn" if lead > 0 else "normal"
    return "behind" if lead <= -9 else "ahead" if lead >= 9 else "normal"


@dataclass
class NFL2008:
    pass_rate: dict  # (down, distance group, near goal, situation) -> log-odds of calling a pass
    throw: dict  # (late down, distance group, zone) -> log-odds of (sack, interception, completion)
    catch_gain: dict  # (zone, distance group) -> real gains, 999 meaning a touchdown
    run_gain: dict
    scramble_gain: list
    sack_loss: list
    lost_fumble: dict  # kind of play -> chance the ball is lost
    fumble_return_td: float
    interceptions: list  # (yards downfield where the defense takes over, returned for a touchdown)
    fourth_down: dict  # (situation, kick zone, distance group) -> chances of (going for it, field goal)
    field_goal: tuple  # log-odds of making it = a + b * distance
    extra_point: float
    two_point: float
    punts: dict  # yards to goal // 10 -> (net yards, returned for a touchdown, kicking team keeps it)
    kickoffs: list  # (receiver's yards to goal, returned for a touchdown, kicking team keeps it)
    onside_kept: float
    penalty_rate: float
    penalties: list  # (on the offense, yards, automatic first down)
    seconds: dict  # (kind of play, situation) -> real seconds until the next snap
    tacklers: float  # players credited per tackle
    tackled: float  # share of runs and catches short of the end zone that end in a credited tackle
    points: list  # expected points: [down][yards to go][yards to goal]
    average_points: float


def _snaps() -> pl.DataFrame:
    """Every row with a ball snapped or kicked, plus what the next one looked like."""
    df = load("nfl_plays_2008").filter(pl.col("season_type") == "REG").sort("game_id", "order_sequence", "play_id")
    df = df.filter(pl.col("posteam").is_not_null() & pl.col("play_type").is_not_null() & (pl.col("qtr") <= 4))
    df = df.with_columns(
        yl=pl.col("yardline_100").cast(pl.Int64), togo=pl.col("ydstogo").cast(pl.Int64), lead=pl.col("score_differential").cast(pl.Int64)
    )
    ahead = lambda c: pl.col(c).shift(-1).over("game_id", "game_half")
    df = df.with_columns(
        next_team=ahead("posteam"), next_yl=ahead("yl"), next_type=ahead("play_type"),
        used=pl.col("half_seconds_remaining") - ahead("half_seconds_remaining"),
        mode=pl.struct("qtr", "half_seconds_remaining", "lead").map_elements(
            lambda r: situation(r["qtr"] > 2, r["half_seconds_remaining"], r["lead"] or 0), return_dtype=pl.String
        ),
        near=pl.col("yl") <= 5,
        group=pl.col("togo").map_elements(distance_group, return_dtype=pl.Int64),
        zone=pl.col("yl").map_elements(zone, return_dtype=pl.Int64),
    )
    return df


def _broaden(rows: list[tuple], keys: list[tuple]) -> dict:
    """Group values by key. Each row lists its keys from exact to broad; thin exact groups use the broad one."""
    found = defaultdict(list)
    for *levels, value in rows:
        for level in levels:
            found[level].append(value)
    return {exact: next(found[k] for k in (exact, *broad) if len(found[k]) >= FEW or k == (exact, *broad)[-1]) for exact, *broad in keys}


def _logistic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    beta = np.zeros(x.shape[1])
    for _ in range(25):
        p = 1 / (1 + np.exp(-x @ beta))
        beta += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x, x.T @ (y - p))
    return beta


def _expected_points(df: pl.DataFrame) -> list:
    table = [[[0.0] * 101 for _ in range(31)] for _ in range(5)]
    shape = lambda yl, togo: np.stack([np.ones_like(yl), yl, yl**2, yl**3, np.log(togo), np.log(togo) * yl], -1)
    for down in range(1, 5):
        real = df.filter((pl.col("down") == down) & pl.col("ep").is_not_null() & (pl.col("half_seconds_remaining") > 120))
        x = shape(real["yl"].to_numpy() / 100, real["togo"].clip(1, 30).to_numpy().astype(float))
        beta = np.linalg.lstsq(x, real["ep"].to_numpy(), rcond=None)[0]
        for togo in range(1, 31):
            table[down][togo] = [0.0, *(shape(np.arange(1, 101) / 100, np.full(100, float(togo))) @ beta).tolist()]
        table[down][0] = table[down][1]
    return table


def measure() -> NFL2008:
    df = _snaps()
    plays = df.filter(pl.col("play_type").is_in(["pass", "run"]) & pl.col("down").is_not_null() & (pl.col("two_point_attempt") == 0))
    dropback = plays.filter(pl.col("qb_dropback") == 1)
    throws = dropback.filter((pl.col("sack") == 0) & (pl.col("qb_scramble") == 0))
    runs = plays.filter((pl.col("play_type") == "run") & (pl.col("qb_scramble") == 0))
    downs, groups, zones = range(1, 5), range(5), range(5)
    modes = ("normal", "hurry", "burn", "behind", "ahead")

    rate = _broaden(
        [((d, g, n, m), (d, g, n), (d, g), p) for d, g, n, m, p in plays.select("down", "group", "near", "mode", "qb_dropback").iter_rows()],
        [((d, g, n, m), (d, g, n), (d, g)) for d in downs for g in groups for n in (False, True) for m in modes],
    )
    pass_rate = {k: logit(np.clip(np.mean(v), 0.02, 0.98)) for k, v in rate.items()}

    keys = [((late, g, z), (late, g), (late,)) for late in (False, True) for g in groups for z in zones]
    chances = lambda frame, col: {
        k: logit(np.clip(np.mean(v), 0.003, 0.97))
        for k, v in _broaden([((d > 2, g, z), (d > 2, g), (d > 2,), x) for d, g, z, x in frame.select("down", "group", "zone", col).iter_rows()], keys).items()
    }
    sack, picked, caught = chances(dropback, "sack"), chances(throws, "interception"), chances(throws.filter(pl.col("interception") == 0), "complete_pass")

    def gains(frame: pl.DataFrame) -> dict:
        rows = frame.select("zone", "group", "yards_gained", "td_team", "posteam").iter_rows()
        rows = [((z, g), (z,), 999 if td == team else int(y or 0)) for z, g, y, td, team in rows]
        # In the open field a touchdown is just a long gain, and has to be able to fall short from further out.
        actual = [((z, g), (z,), int(y or 0)) for z, g, y in frame.select("zone", "group", "yards_gained").iter_rows()]
        rows = [r if r[0][0] <= 2 else a for r, a in zip(rows, actual)]
        return _broaden(rows, [((z, g), (z,)) for z in zones for g in groups])

    lost = lambda frame: float((frame["fumble_lost"] == 1).mean())
    fumbles = plays.filter(pl.col("fumble_lost") == 1)
    to_net = pl.col("yl") - (100 - pl.col("next_yl"))
    td_by_other = (pl.col("touchdown") == 1) & (pl.col("td_team") != pl.col("posteam"))
    taken = throws.filter(pl.col("interception") == 1).with_columns(net=to_net, td=td_by_other)
    taken = taken.filter(pl.col("td") | (pl.col("next_team") == pl.col("defteam")))

    fourth = df.filter((pl.col("down") == 4) & pl.col("play_type").is_in(["pass", "run", "punt", "field_goal"]))
    choice = {"punt": 0, "field_goal": 1, "pass": 2, "run": 2}
    decisions = _broaden(
        [((m, kick_zone(y), g), (kick_zone(y), g), (kick_zone(y),), choice[t]) for m, y, g, t in fourth.select("mode", "yl", "group", "play_type").iter_rows()],
        [((m, z, g), (z, g), (z,)) for m in modes for z in range(7) for g in groups],
    )

    goals = df.filter(pl.col("play_type") == "field_goal")
    made = (goals["field_goal_result"] == "made").to_numpy().astype(float)
    field_goal = _logistic(np.c_[np.ones(len(made)), goals["yl"].to_numpy() + 17.0], made)
    extra = df.filter(pl.col("extra_point_attempt") == 1)
    two = df.filter(pl.col("two_point_attempt") == 1)

    punts = df.filter(pl.col("play_type") == "punt").with_columns(net=to_net, td=td_by_other, kept=pl.col("next_team") == pl.col("posteam"))
    punts = punts.filter(pl.col("next_yl").is_not_null() & (~pl.col("kept") | (pl.col("net") > 0)))
    punt_rows = [((y // 10,), ("any",), (int(n), t, k)) for y, n, t, k in punts.select("yl", "net", "td", "kept").iter_rows()]

    # On kickoffs the receiving team is listed as having the ball.
    kicks = df.filter(pl.col("play_type") == "kickoff")
    onside = pl.col("desc").str.contains("(?i)onside")
    deep = kicks.filter(~onside & pl.col("next_yl").is_not_null()).with_columns(
        td=(pl.col("touchdown") == 1) & (pl.col("td_team") == pl.col("posteam")), kept=pl.col("next_team") != pl.col("posteam")
    )
    short = kicks.filter(onside)

    # Penalties that wiped out the play. Those added on to a finished play are left out.
    live = pl.col("down").is_not_null()
    flags = df.filter((pl.col("play_type") == "no_play") & (pl.col("penalty") == 1) & live & (pl.col("penalty_yards") > 0))
    snaps = plays.height + flags.height

    kind = (
        pl.when(pl.col("sack") == 1).then(pl.lit("sack")).when(pl.col("complete_pass") == 1).then(pl.lit("complete"))
        .when(pl.col("play_type") == "pass").then(pl.lit("incomplete")).when(pl.col("play_type") == "run").then(pl.lit("run"))
        .when(pl.col("play_type") == "no_play").then(pl.lit("penalty")).otherwise(pl.col("play_type"))
    )
    timed = df.filter(pl.col("used").is_between(0, 60) & (pl.col("touchdown").fill_null(0) == 0)).with_columns(kind=kind)
    kinds = ("sack", "complete", "incomplete", "run", "penalty", "punt", "field_goal", "kickoff")
    seconds = _broaden(
        [((k, m), (k,), int(u)) for k, m, u in timed.select("kind", "mode", "used").iter_rows()], [((k, m), (k,)) for k in kinds for m in modes]
    )

    short_of_goal = plays.filter((pl.col("touchdown") == 0) & (pl.col("sack") == 0) & ((pl.col("complete_pass") == 1) | (pl.col("play_type") == "run")))
    credited = sum(short_of_goal[c].is_not_null().sum() for c in short_of_goal.columns if c.endswith("_player_id") and "tackle_" in c and "loss" not in c)
    any_tackle = short_of_goal.select(
        pl.any_horizontal(pl.col("solo_tackle_1_player_id", "assist_tackle_1_player_id", "tackle_with_assist_1_player_id").is_not_null()).sum()
    ).item()
    scores = load("nfl_games").filter((pl.col("season") == 2008) & (pl.col("game_type") == "REG"))
    return NFL2008(
        pass_rate=pass_rate, throw={k: (sack[k], picked[k], caught[k]) for k in sack},
        catch_gain=gains(throws.filter(pl.col("complete_pass") == 1)), run_gain=gains(runs),
        scramble_gain=[int(y or 0) for y in dropback.filter(pl.col("qb_scramble") == 1)["yards_gained"]],
        sack_loss=[int(y or 0) for y in dropback.filter(pl.col("sack") == 1)["yards_gained"]],
        lost_fumble={"run": lost(runs), "complete": lost(throws.filter(pl.col("complete_pass") == 1)), "sack": lost(dropback.filter(pl.col("sack") == 1))},
        fumble_return_td=float(fumbles.select(td_by_other.mean()).item()),
        interceptions=[(int(n) if n is not None else 0, bool(t)) for n, t in taken.select("net", "td").iter_rows()],
        fourth_down={k: (np.mean([c == 2 for c in v]).item(), np.mean([c == 1 for c in v]).item()) for k, v in decisions.items()},
        field_goal=(float(field_goal[0]), float(field_goal[1])),
        extra_point=float((extra["extra_point_result"] == "good").mean()),
        two_point=float((two["two_point_conv_result"] == "success").mean()),
        punts=_broaden(punt_rows, [((b,), ("any",)) for b in range(11)]),
        kickoffs=[(int(y), bool(t), bool(k)) for y, t, k in deep.select("next_yl", "td", "kept").iter_rows()],
        onside_kept=float((short["own_kickoff_recovery"] == 1).mean()),
        penalty_rate=flags.height / snaps,
        penalties=[(t == o, int(y), bool(f)) for t, o, y, f in flags.select("penalty_team", "posteam", "penalty_yards", "first_down_penalty").iter_rows()],
        seconds=seconds, tacklers=credited / any_tackle, tackled=any_tackle / short_of_goal.height,
        points=_expected_points(df), average_points=float((scores["home_score"].mean() + scores["away_score"].mean()) / 2),
    )
