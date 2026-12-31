"""Step 1: download the open data and save clean copies with every betting column removed.

Run with:  uv run python -m nflcfbsim.ingest
"""

import io
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "clean"
NFL_SEASONS = range(1999, 2026)
CFB_SEASONS = range(2001, 2026)

NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
CFB_PLAYS = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/source_espn_cfb_pbp"
CFB_GAMES = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/main/schedules/csv"
CFB_ROSTERS = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/main/cfb/roster/csv"
LSU_TOTALS = "https://www.espn.com/college-football/team/stats/_/id/99/season/2019"

BETTING = re.compile(r"spread|vegas|odds|moneyline|total_line|betting|wager|over_under", re.I)

# Franchises that moved or are spelled differently between files, under one code each.
NFL_CODES = {
    "STL": "LA", "LAR": "LA", "RAM": "LA", "SL": "LA", "SD": "LAC", "SDG": "LAC", "OAK": "LV", "RAI": "LV",
    "LVR": "LV", "GNB": "GB", "KAN": "KC", "NWE": "NE", "NOR": "NO", "SFO": "SF", "TAM": "TB", "ARZ": "ARI",
    "BLT": "BAL", "CLV": "CLE", "HST": "HOU", "JAC": "JAX",
}


def drop_betting(df: pl.DataFrame) -> pl.DataFrame:
    return df.drop([c for c in df.columns if BETTING.search(c)])


def nfl_code(col: str) -> pl.Expr:
    return pl.col(col).replace(NFL_CODES)


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=180) as response:
        return response.read()


def read(url: str) -> pl.DataFrame:
    raw = io.BytesIO(download(url))
    if url.endswith(".parquet"):
        df = pl.read_parquet(raw)
    else:
        df = pl.read_csv(raw, infer_schema_length=0, null_values=["NA", ""])
        # Some files pad short numbers and ids with a space (" 7"), which breaks casts and joins.
        df = df.with_columns(pl.col(pl.String).str.strip_chars())
    return drop_betting(df)


def read_many(urls: list[str]) -> list[pl.DataFrame]:
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(read, urls))


def number(*cols: str) -> list[pl.Expr]:
    return [pl.col(c).cast(pl.Float64, strict=False) for c in cols]


def nfl_games() -> pl.DataFrame:
    df = read("https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv")
    return (
        df.with_columns(*number("season", "week", "home_score", "away_score"), nfl_code("home_team"), nfl_code("away_team"))
        .filter(pl.col("home_score").is_not_null() & pl.col("season").is_between(NFL_SEASONS[0], NFL_SEASONS[-1]))
        .select(
            "game_id", pl.col("season", "week").cast(pl.Int64), "game_type", "home_team", "away_team",
            "home_score", "away_score", (pl.col("location") == "Neutral").alias("neutral"),
        )
    )


def nfl_draft() -> pl.DataFrame:
    df = read(f"{NFLVERSE}/draft_picks/draft_picks.csv")
    return df.select(
        *number("season", "round", "pick", "w_av", "games", "seasons_started"),
        "gsis_id", "pfr_player_id", pl.col("pfr_player_name").alias("player"), "position", "college",
    )


def nfl_rosters() -> pl.DataFrame:
    keep = ["season", "team", "position", "full_name", "birth_date", "college", "gsis_id", "years_exp", "entry_year"]
    parts = read_many([f"{NFLVERSE}/rosters/roster_{y}.csv" for y in NFL_SEASONS])
    return pl.concat([p.select(keep) for p in parts]).with_columns(
        *number("season", "years_exp", "entry_year"), nfl_code("team")
    )


def nfl_player_seasons() -> pl.DataFrame:
    parts = read_many([f"{NFLVERSE}/stats_player/stats_player_reg_{y}.csv" for y in NFL_SEASONS])
    text = {"player_id", "player_name", "player_display_name", "position", "position_group", "recent_team", "season_type"}
    df = pl.concat(parts, how="diagonal").drop("headshot_url", strict=False)
    stats = [c for c in df.columns if c not in text and not c.endswith("_list")]
    return df.with_columns(*number(*stats), nfl_code("recent_team"))


def nfl_team_weeks() -> pl.DataFrame:
    keep = ["season", "week", "team", "season_type", "attempts", "carries", "sacks_suffered", "passing_epa", "rushing_epa"]
    parts = read_many([f"{NFLVERSE}/stats_team/stats_team_week_{y}.csv" for y in NFL_SEASONS])
    return pl.concat([p.select(keep) for p in parts]).with_columns(
        *number(*[c for c in keep if c not in ("team", "season_type")]), nfl_code("team")
    )


def nfl_plays_2008() -> pl.DataFrame:
    return read(f"{NFLVERSE}/pbp/play_by_play_2008.parquet")


def cfb_games() -> pl.DataFrame:
    parts = read_many([f"{CFB_GAMES}/cfb_schedules_{y}.csv" for y in CFB_SEASONS])
    df = pl.concat(parts, how="diagonal")
    fbs = [(pl.col(f"{s}_division").fill_null("fbs").str.to_lowercase() == "fbs").alias(f"{s}_fbs") for s in ("home", "away")]
    return (
        df.with_columns(*number("season", "home_points", "away_points"), *fbs)
        .filter(pl.col("home_points").is_not_null() & pl.col("away_points").is_not_null())
        .select(
            "game_id", pl.col("season").cast(pl.Int64), "season_type", "home_id", "home_team", "home_fbs", "home_points",
            "away_id", "away_team", "away_fbs", "away_points",
            (pl.col("neutral_site").str.to_lowercase() == "true").alias("neutral"),
        )
    )


def cfb_plays() -> pl.DataFrame:
    names = {
        "source_game_id": "game_id", "id": "play_id", "period.number": "period", "clock.displayValue": "clock",
        "drive.id": "drive_id", "drive.team.id": "drive_team_id", "start.team.id": "team_id", "type.text": "type",
        "text": "text", "statYardage": "yards", "start.down": "down", "start.distance": "distance",
        "start.yardsToEndzone": "yards_to_goal", "homeScore": "home_score", "awayScore": "away_score",
        "scoringPlay": "scoring", "isTurnover": "turnover",
    }
    ids = ["game_id", "play_id", "drive_id", "drive_team_id", "team_id"]
    urls = [f"{CFB_PLAYS}/play_by_play_{y}.parquet" for y in CFB_SEASONS]
    parts = [
        p.select([pl.col(a).alias(b) for a, b in names.items()])
        .with_columns(pl.col(ids).cast(pl.String), pl.col("yards", "down", "distance", "yards_to_goal").cast(pl.Float64), season=pl.lit(y))
        for y, p in zip(CFB_SEASONS, read_many(urls))
    ]
    return pl.concat(parts, how="vertical_relaxed")


def cfb_rosters() -> pl.DataFrame:
    seasons = [y for y in range(2004, 2025) if y != 2023]  # 2023 is not published
    parts = read_many([f"{CFB_ROSTERS}/roster_{y}.csv" for y in seasons])
    return pl.concat([p.with_columns(season=pl.lit(y)) for y, p in zip(seasons, parts)], how="diagonal")


def nfl_snaps() -> pl.DataFrame:
    """Share of each game's plays that every NFL player was on the field for (published from 2012)."""
    parts = read_many([f"{NFLVERSE}/snap_counts/snap_counts_{y}.csv" for y in range(2012, 2026)])
    return pl.concat(parts, how="diagonal").with_columns(
        *number("season", "week", "offense_pct", "defense_pct", "st_pct"), nfl_code("team")
    ).select("season", "week", "game_type", "team", "player", "pfr_player_id", "position", "offense_pct", "defense_pct", "st_pct")


def lsu_2019_totals() -> pl.DataFrame:
    """ESPN's season totals. The play data undercounts sacks and has no tackles."""
    page = download(LSU_TOTALS).decode("utf-8")
    state = json.loads(re.search(r"window\['__espnfitt__'\]\s*=\s*(\{.*?\});?</script>", page, re.S)[1])
    rows = []
    for group in state["page"]["content"]["stats"]["playerStats"]:
        for entry in group:
            stats = entry["statGroups"]
            # Defense nests its numbers one level deeper (tackles, sacks, interceptions...).
            for block in stats["stats"] if "stats" in stats["stats"][0] else [stats]:
                rows += [
                    {"player": entry["athlete"]["name"], "position": entry["athlete"].get("position"),
                     "group": stats["title"], "stat": s["name"], "value": float(s["value"])}
                    for s in block["stats"] if s.get("value") not in (None, "")
                ]
    return pl.DataFrame(rows)


TABLES = [nfl_games, nfl_draft, nfl_rosters, nfl_player_seasons, nfl_team_weeks, nfl_plays_2008, nfl_snaps, cfb_games, cfb_plays, cfb_rosters, lsu_2019_totals]


def load(name: str) -> pl.DataFrame:
    return pl.read_parquet(CLEAN / f"{name}.parquet")


def main(refresh: bool = False) -> None:
    CLEAN.mkdir(parents=True, exist_ok=True)
    for table in TABLES:
        path = CLEAN / f"{table.__name__}.parquet"
        if refresh or not path.exists():
            df = drop_betting(table())
            whole = [c for c in ("season", "week", "entry_year", "pick", "round") if c in df.columns]
            df.with_columns(pl.col(whole).cast(pl.Int64)).write_parquet(path)
        df = pl.scan_parquet(path)
        print(f"{table.__name__:20} {df.select(pl.len()).collect().item():>10,} rows")


if __name__ == "__main__":
    main()
