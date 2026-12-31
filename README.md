# 2019 LSU vs the 2008 Detroit Lions

Could the best college football team since 2001 beat a winless NFL team? This project works out how many points
apart the two teams are, then plays the game 10,000 times. No betting data is used anywhere.

![2019 LSU, 15-0, against the 2008 Lions, 0-16: the Lions win 57% of 10,000 simulations](results/thumbnail.png)

## The answer

**The Lions won 5,693 games (57%) and LSU won 4,307 (43%).** The average score was Lions 28.9, LSU 26.6, and Joe
Burrow was the most valuable player in more games than anyone else (3,290).

College teams don't play NFL teams, so the gap between them is an estimate: LSU about 3 points worse. Across the
plausible range, LSU wins anywhere from 17% to 71% of the time.

- [Full report](results/report.md): MVPs, touchdowns, leaders, best single games and how much to trust it
- [A typical game](results/typical_game.txt) and [an LSU win](results/lsu_win.txt), play by play
- [Every game](results/games.csv) and [every player's totals](results/player_totals.csv)

## Run it yourself

You need [uv](https://docs.astral.sh/uv/).

    uv sync
    uv run python -m nflcfbsim.ingest    # download open data, remove betting columns
    uv run python -m nflcfbsim.ratings   # rate every NFL and college team against its own season
    uv run python -m nflcfbsim.link      # put LSU on the NFL's scale and get the point gap
    uv run python -m nflcfbsim.check     # replay real seasons to see if the simulator is believable
    uv run python -m nflcfbsim.matchup   # play LSU against the Lions 10,000 times
    uv run python -m nflcfbsim.report    # write output/report.md
    uv run pytest

Everything is written to `output/`. The files in `results/` are a copy of that folder's report and tables.
The same code and data always give the same 10,000 games.

| File | What it does |
| --- | --- |
| `ingest.py` | downloads scores, plays, rosters and player stats |
| `ratings.py` | rates teams against their own season |
| `link.py` | estimates the point gap between LSU and the Lions |
| `league.py` | measures how 2008 NFL football was played |
| `teams.py` | who gets the ball on each team, and how well they use it |
| `engine.py` | plays one game, snap by snap |
| `check.py`, `matchup.py`, `report.py` | realism check, the 10,000 games, the write-up |

## Where the data comes from

- [nflverse](https://github.com/nflverse/nflverse-data) (CC BY 4.0): NFL plays, rosters and player stats, and
  [NFL scores](https://github.com/nflverse/nfldata)
- [sportsdataverse](https://github.com/sportsdataverse/sportsdataverse-data) and
  [cfbfastR](https://github.com/sportsdataverse/cfbfastR-data) (CC BY 4.0): college plays, schedules and rosters
- [ESPN](https://www.espn.com/college-football/team/stats/_/id/99/season/2019): LSU's 2019 season totals
- Small tables typed in by hand, with their sources, are in [`data/reference`](data/reference/README.md)

The data was cleaned and combined, and the betting columns were removed. The simulated results are not real statistics.
This project isn't connected to LSU, the Detroit Lions, the NFL or the NCAA.
