"""Step 5: turn the simulated games into output/report.md, plus play-by-play for two of them.

Run with:  uv run python -m nflcfbsim.report
"""

import json

import polars as pl

from nflcfbsim.engine import Game
from nflcfbsim.matchup import GAMES, SEED, one_game, real_teams
from nflcfbsim.ratings import OUTPUT
from nflcfbsim.teams import LIONS, LSU

SHORT = {LSU: "LSU", LIONS: "Lions"}


def table(headers: list[str], rows: list) -> str:
    cell = lambda v: f"{v:,}" if isinstance(v, int) else str(v)
    lines = [headers, ["---", *["---:"] * (len(headers) - 1)], *rows]
    return "\n".join("| " + " | ".join(cell(v) for v in row) + " |" for row in lines)


def totals(players: pl.DataFrame) -> pl.DataFrame:
    """Everyone's numbers over the whole series. Quarterbacks who shared the job are averaged over their own starts."""
    stats = [c for c in players.columns if c not in ("game", "team", "player")]
    everyone = players.group_by("team", "player").agg(pl.col(stats).sum(), starts=(pl.col("attempts") > 0).sum())
    return everyone.with_columns(
        games=pl.when(pl.col("starts") > 0).then("starts").otherwise(GAMES), touchdowns=pl.sum_horizontal("rush_tds", "rec_tds", "return_tds")
    )


def leaders(everyone: pl.DataFrame, stat: str, label: str, extra: dict[str, str] | None = None, top: int = 6) -> str:
    extra = extra or {}
    rows = [
        [r["player"], SHORT[r["team"]], r[stat], f"{r[stat] / r['games']:.{1 if r[stat] / r['games'] >= 10 else 2}f}", *[r[c] for c in extra]]
        for r in everyone.sort(stat, "player", descending=[True, False]).head(top).iter_rows(named=True)
    ]
    return table(["Player", "Team", label, "Per game", *extra.values()], rows)


def best_games(games: pl.DataFrame, players: pl.DataFrame) -> str:
    players = players.with_columns(touchdowns=pl.sum_horizontal("rush_tds", "rec_tds", "return_tds")).join(games.select("game", "lsu", "lions"), on="game")
    wanted = [
        ("pass_yards", "Passing yards"), ("pass_tds", "Touchdown passes"), ("rush_yards", "Rushing yards"), ("rec_yards", "Receiving yards"), ("receptions", "Catches"),
        ("touchdowns", "Touchdowns scored"), ("tackles", "Tackles"), ("sacks", "Sacks"), ("interceptions", "Interceptions"),
    ]
    rows = []
    for stat, label in wanted:
        r = players.sort(stat, "value", "game", descending=[True, True, False]).row(0, named=True)
        rows.append([label, r[stat], r["player"], SHORT[r["team"]], f"LSU {r['lsu']}, Lions {r['lions']}"])
    return table(["Record", "Number", "Player", "Team", "Final score"], rows)


def box_score(players: pl.DataFrame) -> str:
    out = []
    for team in (LSU, LIONS):
        mine, lines = players.filter(pl.col("team") == team), []
        rows = lambda stat: mine.filter(pl.col(stat) > 0).sort(stat, "player", descending=[True, False]).iter_rows(named=True)
        for r in rows("attempts"):
            lines.append([r["player"], "Passing", f"{r['completions']}/{r['attempts']}, {r['pass_yards']} yds, {r['pass_tds']} TD, {r['interceptions_thrown']} INT, sacked {r['sacked']}"])
        for r in rows("carries"):
            lines.append([r["player"], "Rushing", f"{r['carries']} for {r['rush_yards']} yds, {r['rush_tds']} TD"])
        for r in rows("receptions"):
            lines.append([r["player"], "Receiving", f"{r['receptions']} for {r['rec_yards']} yds, {r['rec_tds']} TD"])
        for r in list(rows("tackles"))[:5]:
            lines.append([r["player"], "Defense", ", ".join(f"{r[c]} {word}{'s' if r[c] != 1 and word != 'INT' else ''}" for c, word in (("tackles", "tackle"), ("sacks", "sack"), ("interceptions", "INT")) if r[c])])
        for r in rows("field_goal_tries"):
            lines.append([r["player"], "Kicking", f"{r['field_goals']}/{r['field_goal_tries']} field goals"])
        out.append(f"**{SHORT[team]}**\n\n" + table(["Player", "", "Line"], lines).replace("---:", "---"))
    return "\n\n".join(out)


def replay(row: dict, pair: tuple) -> Game:
    """Play one of the 10,000 again with the commentary on. The same seed gives the same game."""
    game = one_game(pair, (row["lsu_push"], row["lions_push"]), f"{SEED} game {row['game']}", keep_log=True)
    if game.score != [row["lsu"], row["lions"]]:
        raise RuntimeError(f"game {row['game']} came out differently on replay; run nflcfbsim.matchup again")
    return game


def pick_typical(games: pl.DataFrame) -> dict:
    """The game closest to the average score of the games given."""
    far = sum((pl.col(c) - games[c].mean()).abs() for c in ("lsu", "lions")) + 0.2 * (pl.col("gap") - games["gap"].median()).abs()
    return games.filter(pl.col("overtimes") == 0).sort(far, "game").row(0, named=True)


def write() -> str:
    games, players = pl.read_parquet(OUTPUT / "games.parquet"), pl.read_parquet(OUTPUT / "players.parquet")
    ends = {r["end"]: r for r in pl.read_csv(OUTPUT / "gap_ends.csv").iter_rows(named=True)}
    check, link = (json.loads((OUTPUT / f"{n}.json").read_text()) for n in ("check", "link"))
    everyone, pair = totals(players), real_teams()
    n = games.height
    margin = pl.col("lsu") - pl.col("lions")
    lsu_wins = games.filter(margin > 0).height
    wins = {LSU: lsu_wins, LIONS: n - lsu_wins}
    winner = max(wins, key=wins.get)
    score = lambda r: f"LSU {r['lsu']}, Lions {r['lions']}"
    big_lsu, big_lions = games.sort(margin, descending=True).row(0, named=True), games.sort(margin).row(0, named=True)
    overtime = games.filter(pl.col("overtimes") > 0)

    mvps = games.group_by(player="mvp", team="mvp_team").agg(n=pl.len()).join(everyone, on=["player", "team"]).sort("n", "player", descending=[True, False])
    series = mvps.row(0, named=True)
    losing = games.filter((margin > 0) != (pl.col("mvp_team") == LSU)).height
    scorer = everyone.sort("touchdowns", descending=True).row(0, named=True)
    thrower = everyone.sort("pass_tds", descending=True).row(0, named=True)
    share = lambda k: f"{ends[k]['lsu_wins'] / ends[k]['games']:.0%}"
    gap = link["gap_lsu_minus_lions"]
    word = lambda g: f"{abs(g):.1f} points {'better' if g > 0 else 'worse'}"

    text = [f"""# 2019 LSU vs the 2008 Lions: {n:,} games

**The {SHORT[winner]} won {wins[winner]:,} of {n:,} games ({wins[winner] / n:.1%}). {SHORT[LSU if winner == LIONS else LIONS]} won {n - wins[winner]:,} ({1 - wins[winner] / n:.1%}).**

- **Series MVP:** {series['player']} ({SHORT[series['team']]}), best player on the field in {series['n']:,} games
- **Most touchdowns scored:** {scorer['player']} ({SHORT[scorer['team']]}), {scorer['touchdowns']:,}
- **Most touchdown passes:** {thrower['player']} ({SHORT[thrower['team']]}), {thrower['pass_tds']:,}
- **Average score:** Lions {games['lions'].mean():.1f}, LSU {games['lsu'].mean():.1f}

2008 NFL rules on a neutral field, with overtime until someone wins. No betting data is used anywhere.

## How much to trust it

The answer depends mostly on how a college team compares with an NFL team, which nobody can measure directly. The best estimate is that LSU was {word(gap['middle'])} than the Lions, but anywhere from {word(gap['low'])} to {word(gap['high'])} is plausible. Every game draws its own value from that range. Holding it still shows how much it matters:
""",
        table(["If LSU was really...", "LSU wins", "Lions win"], [
            [word(ends[k]["gap"]), f"{ends[k]['lsu_wins']:,}", f"{ends[k]['games'] - ends[k]['lsu_wins']:,}"] for k in ("low", "middle", "high")
        ]),
        f"""
So LSU wins somewhere between {share('low')} and {share('high')} of the time, depending on that one number.

## The games
""",
        table(["", "Result"], [
            ["Decided by 3 points or fewer", games.filter(margin.abs() <= 3).height],
            ["Decided by 21 or more", games.filter(margin.abs() >= 21).height],
            ["Went to overtime", f"{overtime.height:,} (LSU won {overtime.filter(margin > 0).height:,})"],
            ["LSU's biggest win", score(big_lsu)], ["Lions' biggest win", score(big_lions)],
            ["Shutouts", f"{games.filter(pl.col('lions') == 0).height} by LSU, {games.filter(pl.col('lsu') == 0).height} by the Lions"],
        ]),
        f"""
## Most valuable player

Each game's MVP is the player on either team who added the most expected points: how much his plays moved his team's scoring chances up or down. {losing:,} of the {n:,} MVPs were on the losing team.
""",
        table(["Player", "Team", "Game MVPs", "Games played", "Share of his games"], [[r["player"], SHORT[r["team"]], r["n"], r["games"], f"{r['n'] / r['games']:.0%}"] for r in mvps.head(10).iter_rows(named=True)]),
        """
The Lions used three quarterbacks in 2008. Each game picks one of them by how much he really played, so they split the Lions' chances. Quarterbacks win most MVPs because they are involved in the most plays.

## Touchdowns

Counted for the player who scored.
""",
        leaders(everyone, "touchdowns", "Touchdowns", {"rush_tds": "Rushing", "rec_tds": "Receiving", "return_tds": "Returns"}, 10),
        "\nTouchdown passes, counted separately:\n",
        leaders(everyone, "pass_tds", "TD passes", {"games": "Games"}, 4),
        "\n## Leaders\n\n### Passing\n",
        leaders(everyone, "pass_yards", "Yards", {"completions": "Completions", "attempts": "Attempts", "interceptions_thrown": "INT", "sacked": "Sacked"}, 4),
        "\n### Rushing\n", leaders(everyone, "rush_yards", "Yards", {"carries": "Carries", "rush_tds": "TD"}),
        "\n### Receiving\n", leaders(everyone, "rec_yards", "Yards", {"receptions": "Catches", "targets": "Targets", "rec_tds": "TD"}),
        "\n### Tackles\n", leaders(everyone, "tackles", "Tackles"), "\n### Sacks\n", leaders(everyone, "sacks", "Sacks"),
        "\n### Interceptions\n", leaders(everyone, "interceptions", "Interceptions"),
        "\n## Best single games\n", best_games(games, players),
    ]
    chosen = {"typical_game": ("A typical game", pick_typical(games)), "lsu_win": ("A typical LSU win", pick_typical(games.filter(margin > 0)))}
    for name, (title, row) in chosen.items():
        played = replay(row, pair)
        (OUTPUT / f"{name}.txt").write_text(f"Game {row['game']}: {score(row)}\nThe score before each play is shown LSU first.\n\n" + "\n".join(played.log) + "\n")
        text += [f"\n## {title}: {score(row)}\n\nGame {row['game']:,}. MVP: {row['mvp']}. Every play is in `{name}.txt`.\n", box_score(players.filter(pl.col("game") == row["game"]))]

    league, det, lsu = check["league"], check["lions"], check["lsu"]
    star = lambda who, player, stat: "{real:.0f} / {simulated:.0f}".format(**who["players"][player][stat])
    miss = league["miss_from_rating"]
    text += ["\n## Does the simulator behave like real football?\n\nBefore this matchup it replayed the real 2008 NFL season and both teams' own seasons.\n",
        table(["", "Real", "Simulated"], [
            ["Points per team, 2008 NFL", f"{league['points_a_team']['real']:.1f}", f"{league['points_a_team']['simulated']:.1f}"],
            ["How far games land from what the ratings expect (points)", f"{miss['real, typical season']:.1f} in a typical season, {miss['real 2008']:.1f} in 2008", f"{miss['simulated']:.1f}"],
            ["Lions' record", det["real_record"], f"{det['simulated_wins']['average']:.1f} wins on average"],
            ["Lions' points for / against", "{:.1f} / {:.1f}".format(*det["real_points"]), "{:.1f} / {:.1f}".format(*det["simulated_points"])],
            ["LSU's record", lsu["real_record"], f"{lsu['simulated_wins']['average']:.1f} wins on average"],
            ["LSU's points for / against", "{:.1f} / {:.1f}".format(*lsu["real_points"]), "{:.1f} / {:.1f}".format(*lsu["simulated_points"])],
            *[[label, *star(who, player, stat).split(" / ")] for label, who, player, stat in (
                ("Calvin Johnson receiving yards", det, "Calvin Johnson", "rec_yards"), ("Calvin Johnson touchdown catches", det, "Calvin Johnson", "rec_tds"),
                ("Kevin Smith rushing yards", det, "Kevin Smith", "rush_yards"), ("Joe Burrow touchdown passes", lsu, "Joe Burrow", "pass_tds"),
                ("Ja'Marr Chase receiving yards", lsu, "Ja'Marr Chase", "rec_yards"))],
            ["Sacks of Joe Burrow and LSU", f"{lsu['real_team']['sacked'][0]:.0f}", f"{lsu['team']['sacked'][0]:.0f}"],
        ]),
        """
## What it leaves out

- **The point gap is the weak spot.** It rests on players who appeared in both leagues and on the old College All-Star Games. Outside opinion is usually harsher on college teams than this.
- **How LSU's rating splits between offense and defense is estimated** from its college season. That affects scores and player stats, but hardly affects who wins.
- **Half of LSU's playing style is assumed to carry over**, such as how often it passes and how accurate Burrow is.
- **Sacks in LSU's replayed season come out far too low**, because LSU was much further above its college opponents than any NFL team is above another. Against the Lions the teams are close, so this matters much less.
- **No injuries, weather, fatigue or coaching decisions** beyond what average 2008 teams did in each situation. Punts and kickoffs are average for both teams.
"""]
    report = "\n".join(text)
    (OUTPUT / "report.md").write_text(report)
    games.write_csv(OUTPUT / "games.csv", float_precision=2)
    everyone.sort("team", "value", descending=[False, True]).write_csv(OUTPUT / "player_totals.csv", float_precision=1)
    return report


if __name__ == "__main__":
    report = write()
    print(report[: report.index("## The games")])
    print(f"Full report: {OUTPUT / 'report.md'}")
