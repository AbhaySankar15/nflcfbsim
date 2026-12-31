"""Turn the wording of college plays into player stats.

Scoring plays have their own wording, so both forms have to be read:
  "Joe Burrow pass complete to Ja'Marr Chase for 12 yds to the LSU 40"
  "Ja'Marr Chase 52 Yd pass from Joe Burrow (Cade York Kick)"
Seasons before 2005 and after 2024 use other wordings that this does not read, so they are left out.
"""

import polars as pl

from nflcfbsim.ingest import load

READABLE = (2005, 2024)
NAME = r"([A-Z][\w.'\-]*(?: [\w.'\-]+){1,4}?)"
SCHOOL = r"(?: \([^)]*\))?"


def name_key(col: str | pl.Expr) -> pl.Expr:
    """Match names across sources: lower case, no punctuation, no Jr./III."""
    e = pl.col(col) if isinstance(col, str) else col
    return e.str.to_lowercase().str.replace_all(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "").str.replace_all(r"[^a-z]", "")


def scrimmage(plays: pl.DataFrame | None = None) -> pl.DataFrame:
    """One row per run or pass, with the players involved, yards gained and whether it scored."""
    df = load("cfb_plays").filter(pl.col("season").is_between(*READABLE)) if plays is None else plays
    t = pl.col("text")
    first = lambda *patterns: pl.coalesce([t.str.extract(p) for p in patterns])
    df = df.with_columns(
        passer=first(
            # Scoring plays name the receiver first, so their wording has to be tried first.
            rf"(?:Yd|yard) pass from {NAME}(?: \(|$)", rf"^{NAME}{SCHOOL} pass", rf"^{NAME}{SCHOOL} sacked",
        ),
        receiver=first(
            rf"pass complete .*?\bto {NAME}{SCHOOL}(?: for|\.|,|$)", rf"^{NAME} \d+ Yd pass from", rf"^{NAME} \d+ yard pass from",
        ),
        runner=first(
            rf"^{NAME}{SCHOOL} (?:run|rush|rushed|scramble)", rf"^{NAME} \d+ (?:Yd|yard) [Rr]un",
        ),
        said=first(r"for (?:a )?(?:gain of )?(-?\d+) y(?:ar)?ds?", r" (\d+) (?:Yd|yard) (?:pass|[Rr]un)").cast(pl.Float64, strict=False),
        loss=t.str.contains(r"for (?:a )?loss of \d+"),
        lost=t.str.extract(r"loss of (\d+)").cast(pl.Float64, strict=False),
        touchdown=t.str.contains(r"\bTD\b|(?i)touchdown|Yd pass from|(?i)Yd run|yard pass from|(?i)yard run"),
        intercepted=t.str.contains("(?i)intercepted"),
        sacked=t.str.contains("(?i)sacked"),
        nullified=t.str.contains(r"(?i)no play|nullified"),
    )
    kind = (
        pl.when("sacked").then(pl.lit("sack")).when("intercepted").then(pl.lit("interception"))
        .when(pl.col("receiver").is_not_null() & pl.col("passer").is_not_null()).then(pl.lit("complete"))
        .when(pl.col("passer").is_not_null() & t.str.contains("(?i)incomplet")).then(pl.lit("incomplete"))
        .when(pl.col("runner").is_not_null()).then(pl.lit("run"))
    )
    gained = pl.when("loss").then(-pl.col("lost")).otherwise(pl.col("said")).fill_null(0)
    return (
        df.with_columns(kind=kind, gained=pl.when(kind.is_in(["incomplete", "interception"])).then(0).otherwise(gained))
        .filter(pl.col("kind").is_not_null() & ~pl.col("nullified") & pl.col("gained").is_between(-60, 99))
        .with_columns(touchdown=pl.col("touchdown") & pl.col("kind").is_in(["complete", "run"]))
        .unique(["game_id", "play_id"], maintain_order=True)
        .unique(["game_id", "drive_id", "text", "clock"], maintain_order=True)
        .drop("said", "loss", "lost", "nullified", "sacked", "intercepted")
    )


def player_seasons(plays: pl.DataFrame) -> pl.DataFrame:
    """Passing, rushing and receiving lines for every player, by season and team id."""
    by = ["season", "drive_team_id"]
    is_ = lambda k: pl.col("kind") == k
    passing = plays.filter(pl.col("passer").is_not_null() & ~is_("run")).group_by(*by, pl.col("passer").alias("player")).agg(
        completions=is_("complete").sum(), attempts=(~is_("sack")).sum(), pass_yards=pl.col("gained").filter(is_("complete")).sum(),
        pass_tds=pl.col("touchdown").sum(), interceptions=is_("interception").sum(), sacked=is_("sack").sum(),
    )
    rushing = plays.filter(is_("run")).group_by(*by, pl.col("runner").alias("player")).agg(
        carries=pl.len(), rush_yards=pl.col("gained").sum(), rush_tds=pl.col("touchdown").sum()
    )
    receiving = plays.filter(is_("complete")).group_by(*by, pl.col("receiver").alias("player")).agg(
        receptions=pl.len(), rec_yards=pl.col("gained").sum(), rec_tds=pl.col("touchdown").sum()
    )
    key = [*by, "player"]
    return passing.join(rushing, on=key, how="full", coalesce=True).join(receiving, on=key, how="full", coalesce=True).fill_null(0)
