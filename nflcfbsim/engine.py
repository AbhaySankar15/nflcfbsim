"""Plays one football game, snap by snap, under 2008 NFL rules on a neutral field."""

import math
import random
from bisect import bisect_right
from collections import defaultdict

from nflcfbsim.league import NFL2008, distance_group, kick_zone, situation, zone
from nflcfbsim.teams import Pick, Quarterback, Team

STATS = (
    "attempts", "completions", "pass_yards", "pass_tds", "interceptions_thrown", "sacked", "carries", "rush_yards", "rush_tds",
    "targets", "receptions", "rec_yards", "rec_tds", "return_tds", "fumbles_lost", "tackles", "sacks", "interceptions",
    "passes_defended", "fumbles_forced", "field_goals", "field_goal_tries", "extra_points", "points", "value",
)
S = {name: i for i, name in enumerate(STATS)}
HALF, OVERTIME = 1800, 900
TOUCHDOWN = 999


def chance(log_odds: float) -> float:
    return 1 / (1 + math.exp(-log_odds))


class Game:
    """push[i] shifts team i's offense, in points a game, on top of both teams' styles."""

    def __init__(self, league: NFL2008, effect: tuple, teams: tuple[Team, Team], push: tuple[float, float], seed, keep_log: bool = False, keep_box: bool = True):
        self.league, self.teams = league, teams
        self.random = random.Random(seed).random
        self.log: list[str] | None = [] if keep_log else None
        self.box = defaultdict(lambda: [0] * len(STATS))  # (team, player) -> stats
        if not keep_box:
            self.add = lambda *_, **__: None  # trial games only need the score
        self.score = [0, 0]
        self.period, self.overtimes = 0, 0
        self.passers = [self.quarterback(t) for t in teams]
        self.shift = [
            tuple(o + d + e * push[i] + c for o, d, e, c in zip(teams[i].offense_style, teams[1 - i].defense_style, effect, (*self.passers[i].change, 0.0)))
            for i in (0, 1)
        ]

    # ------------------------------------------------------------ small helpers

    def quarterback(self, team: Team) -> Quarterback:
        name = self.pick(Pick.of({q.name: q.share for q in team.quarterbacks}))
        return next(q for q in team.quarterbacks if q.name == name)

    def pick(self, who: Pick) -> str:
        return who.names[bisect_right(who.running_total, self.random() * who.running_total[-1])]

    def one_of(self, values: list):
        return values[int(self.random() * len(values))]

    def add(self, team: int, player: str, **stats) -> None:
        line = self.box[team, player]
        for name, value in stats.items():
            line[S[name]] += value

    def say(self, text: str) -> None:
        if self.log is not None:
            left = max(self.clock, 0)
            quarter = f"OT{self.overtimes}" if self.overtimes else f"Q{self.period * 2 + (1 if left > 900 else 2)}"
            shown = left if self.overtimes or left <= 900 else left - 900
            where = f"{self.down}&{self.togo} at {self.spot()}" if self.down else "kickoff"
            clock, score = f"{shown // 60}:{shown % 60:02d}", f"{self.score[0]}-{self.score[1]}"
            self.log.append(f"{quarter} {clock:>5}  {score:>5}  {self.teams[self.ball].name:11} {where:18} {text}")

    def spot(self) -> str:
        return "midfield" if self.yl == 50 else f"own {100 - self.yl}" if self.yl > 50 else f"opp {self.yl}"

    @property
    def lead(self) -> int:
        return self.score[self.ball] - self.score[1 - self.ball]

    def mode(self) -> str:
        return "normal" if self.overtimes else situation(self.period == 1, self.clock, self.lead)

    def tick(self, kind: str) -> None:
        self.clock -= self.one_of(self.league.seconds[kind, self.mode()])

    def worth(self) -> float:
        """Expected points for the offense right now."""
        return self.league.points[self.down][min(self.togo, 30)][self.yl]

    def worth_first(self, yl: int) -> float:
        return self.league.points[1][min(10, yl)][yl]

    # ------------------------------------------------------------ the game

    def play(self) -> "Game":
        opener = int(self.random() < 0.5)
        for self.period in (0, 1):
            self.clock = HALF
            self.kickoff(opener if self.period == 0 else 1 - opener)
            while self.clock > 0:
                self.snap()
        while self.score[0] == self.score[1]:
            # Sudden death. The 2008 rules allowed a tie after one overtime; here another is played.
            self.overtimes += 1
            self.clock = OVERTIME
            self.kickoff(int(self.random() < 0.5))
            while self.clock > 0 and self.score[0] == self.score[1]:
                self.snap()
        return self

    def set_ball(self, team: int, yl: int) -> None:
        self.ball, self.yl, self.down, self.togo = team, max(1, min(99, yl)), 1, 0
        self.togo = min(10, self.yl)

    def kickoff(self, kicker: int, back: int = 0) -> None:
        """back: how much closer the receivers start, after a safety."""
        self.ball, self.down, self.togo, self.yl = kicker, 0, 0, 70
        behind = -self.lead
        late = self.period == 1 and not self.overtimes and behind > 0 and (self.clock <= 150 or (self.clock <= 300 and behind > 8))
        if late and not back:
            kept = self.random() < self.league.onside_kept
            self.say("onside kick, " + ("recovered" if kept else "not recovered"))
            self.clock -= 3
            return self.set_ball(kicker, 57) if kept else self.set_ball(1 - kicker, 43)
        yl, td, kept = self.one_of(self.league.kickoffs)
        self.tick("kickoff")
        if td:
            returner = self.pick(self.teams[1 - kicker].kick_returners)
            self.say(f"kickoff returned for a touchdown by {returner}")
            self.touchdown(1 - kicker, returner, return_tds=1, value=7 - self.worth_first(73))
        else:
            self.set_ball(kicker if kept else 1 - kicker, yl if kept else yl - back)

    def snap(self) -> None:
        league, second_half = self.league, self.period == 1
        self.start = self.worth()
        if second_half and not self.overtimes and self.lead > 0 and self.clock <= 40 * (4 - self.down) and self.clock <= 100:
            self.say("kneels")
            self.clock -= 40
            self.down = min(self.down + 1, 4)
            return
        if self.clock <= 8 and self.yl <= 37 and (not second_half or self.overtimes or -3 <= self.lead <= 0):
            return self.field_goal()
        if self.down == 4:
            choice = self.fourth_down()
            if choice != "go":
                return self.field_goal() if choice == "kick" else self.punt()
        if self.random() < league.penalty_rate:
            return self.penalty()
        logit = league.pass_rate[self.down, distance_group(self.togo), self.yl <= 5, self.mode()] + self.teams[self.ball].pass_lean
        self.dropback() if self.random() < chance(logit) else self.run()

    def fourth_down(self) -> str:
        behind = -self.lead
        if self.overtimes:
            if self.yl <= 35:
                return "kick"
        elif self.period == 1 and behind > 0 and self.clock <= 300:
            if self.yl <= 35 and (behind <= 3 or 9 <= behind <= 11):
                return "kick"
            if self.clock <= 180 or self.yl <= 50:
                return "go"
        go, kick = self.league.fourth_down[self.mode(), kick_zone(self.yl), distance_group(self.togo)]
        roll = self.random()
        return "go" if roll < go else "kick" if roll < go + kick else "punt"

    # ------------------------------------------------------------ plays from scrimmage

    def dropback(self) -> None:
        me, them = self.ball, 1 - self.ball
        offense, defense, passer = self.teams[me], self.teams[them], self.passers[me].name
        if self.random() < self.passers[me].scramble:
            gain = self.one_of(self.league.scramble_gain)
            return self.finish_run(passer, gain, "scrambles")
        change = self.shift[me]
        sack, picked, caught = self.league.throw[self.down > 2, distance_group(self.togo), zone(self.yl)]
        if self.random() < chance(sack + change[0]):
            return self.sacked(passer)
        near = self.yl <= 20
        target = self.pick(offense.targets_near_goal if near else offense.targets)
        self.add(me, passer, attempts=1)
        if self.random() < chance(picked + change[1]):
            return self.intercepted(passer)
        self.add(me, target, targets=1)
        hands, stretch = offense.hands[target]
        if self.random() >= chance(caught + change[2] + hands):
            value = self.after_gain(0) - self.start
            self.add(me, passer, value=value)
            self.add(me, target, value=value)
            breaker = ""
            if self.random() < 0.35:
                breaker = self.pick(defense.pass_breakers)
                self.add(them, breaker, passes_defended=1)
            self.say(f"{passer} incomplete to {target}" + (f", broken up by {breaker}" if breaker else ""))
            return self.advance(0, "incomplete")
        gain = self.stretch(self.one_of(self.league.catch_gain[zone(self.yl), distance_group(self.togo)]), stretch * math.exp(change[3]))
        scored = gain >= self.yl
        gain = min(gain, self.yl)
        value = (7 if scored else self.after_gain(gain)) - self.start
        self.add(me, passer, completions=1, pass_yards=gain, pass_tds=int(scored), value=value)
        self.add(me, target, receptions=1, rec_yards=gain, value=value)
        self.say(f"{passer} to {target} for {gain}" + (", TOUCHDOWN" if scored else ""))
        if scored:
            return self.touchdown(me, target, rec_tds=1)
        self.tackle(them)
        if self.random() < self.league.lost_fumble["complete"]:
            return self.fumble(target, gain, "complete")
        self.advance(gain, "complete")

    def run(self) -> None:
        offense = self.teams[self.ball]
        runner = self.pick(offense.carries_near_goal if self.yl <= 5 else offense.carries)
        gain = self.one_of(self.league.run_gain[zone(self.yl), distance_group(self.togo)])
        self.finish_run(runner, self.stretch(gain, offense.legs[runner] * math.exp(self.shift[self.ball][4])), "runs")

    def stretch(self, gain: int, by: float) -> int:
        if gain <= 0 or gain == TOUCHDOWN:
            return gain
        longer = gain * by
        return int(longer) + (self.random() < longer - int(longer))

    def finish_run(self, runner: str, gain: int, verb: str) -> None:
        me, scored = self.ball, gain >= self.yl
        gain = min(gain, self.yl)
        self.say(f"{runner} {verb} for {gain}" + (", TOUCHDOWN" if scored else ""))
        self.add(me, runner, carries=1, rush_yards=gain)
        if scored:
            return self.touchdown(me, runner, rush_tds=1, value=7 - self.start)
        if self.yl - gain >= 100:
            self.add(me, runner, value=-2 - self.start)
            return self.safety()
        self.add(me, runner, value=self.after_gain(gain) - self.start)
        self.tackle(1 - me)
        if self.random() < self.league.lost_fumble["run"]:
            return self.fumble(runner, gain, "run")
        self.advance(gain, "run")

    def sacked(self, passer: str) -> None:
        me, them, loss = self.ball, 1 - self.ball, self.one_of(self.league.sack_loss)
        rusher = self.pick(self.teams[them].sackers)
        self.say(f"{passer} sacked by {rusher} for {-loss}")
        safety = self.yl - loss >= 100
        value = (-2 if safety else self.after_gain(loss)) - self.start
        self.add(me, passer, sacked=1, value=value)
        self.add(them, rusher, sacks=1, tackles=1, value=-value)
        if safety:
            return self.safety()
        if self.random() < self.league.lost_fumble["sack"]:
            return self.fumble(passer, loss, "sack")
        self.advance(loss, "sack")

    def intercepted(self, passer: str) -> None:
        me, them = self.ball, 1 - self.ball
        defender = self.pick(self.teams[them].interceptors)
        downfield, scored = self.one_of(self.league.interceptions)
        spot = self.yl - downfield
        theirs = 80 if spot <= 0 else max(1, min(99, 100 - spot))
        value = (-7 if scored else -self.worth_first(theirs)) - self.start
        self.add(me, passer, interceptions_thrown=1, value=value)
        self.add(them, defender, interceptions=1, passes_defended=1, value=-value)
        self.say(f"{passer} INTERCEPTED by {defender}" + (", returned for a TOUCHDOWN" if scored else ""))
        self.tick("incomplete")
        if scored:
            return self.touchdown(them, defender, return_tds=1)
        self.set_ball(them, theirs)

    def fumble(self, carrier: str, gain: int, kind: str) -> None:
        """The value of the gain itself is already credited; this adds the cost of losing the ball."""
        me, them = self.ball, 1 - self.ball
        kept = self.after_gain(gain)
        spot = max(1, min(99, self.yl - gain))
        scored = self.random() < self.league.fumble_return_td
        cost = (-7 if scored else -self.worth_first(100 - spot)) - kept
        stripper = self.pick(self.teams[them].strippers)
        self.add(me, carrier, fumbles_lost=1, value=cost)
        self.add(them, stripper, fumbles_forced=1, value=-cost)
        self.say(f"{carrier} FUMBLES, forced by {stripper}" + (", returned for a TOUCHDOWN" if scored else ""))
        self.tick(kind)
        if scored:
            return self.touchdown(them, self.pick(self.teams[them].tacklers), return_tds=1)
        self.set_ball(them, 100 - spot)

    def tackle(self, team: int) -> None:
        if self.random() < self.league.tackled:
            first = self.pick(self.teams[team].tacklers)
            self.add(team, first, tackles=1)
            if self.random() < self.league.tacklers - 1:
                second = self.pick(self.teams[team].tacklers)
                if second != first:
                    self.add(team, second, tackles=1)

    def after_gain(self, gain: int) -> float:
        """Expected points for the offense once this gain is added on."""
        yl = max(1, min(99, self.yl - gain))
        if gain >= self.togo:
            return self.worth_first(yl)
        if self.down == 4:
            return -self.worth_first(100 - yl)
        return self.league.points[self.down + 1][min(self.togo - gain, 30)][yl]

    def advance(self, gain: int, kind: str) -> None:
        self.tick(kind)
        self.yl = min(99, self.yl - gain)
        if gain >= self.togo:
            self.set_ball(self.ball, self.yl)
        elif self.down == 4:
            self.set_ball(1 - self.ball, 100 - self.yl)
        else:
            self.down, self.togo = self.down + 1, self.togo - gain

    def penalty(self) -> None:
        on_offense, yards, automatic = self.one_of(self.league.penalties)
        self.say(f"penalty on the {'offense' if on_offense else 'defense'}, {yards} yards")
        self.tick("penalty")
        if on_offense:
            yards = min(yards, (100 - self.yl) // 2)
            self.yl, self.togo = min(99, self.yl + yards), self.togo + yards
        else:
            yards = min(yards, self.yl - 1) if yards > 15 else min(yards, max(self.yl // 2, 0))
            self.yl, self.togo = self.yl - yards, self.togo - yards
            if automatic or self.togo <= 0:
                self.set_ball(self.ball, self.yl)

    # ------------------------------------------------------------ kicks and scores

    def field_goal(self) -> None:
        me, team, distance = self.ball, self.teams[self.ball], self.yl + 17
        a, b = self.league.field_goal
        good = self.random() < chance(a + b * distance + team.kicking)
        self.say(f"{team.kicker} {distance}-yard field goal {'GOOD' if good else 'missed'}")
        start = max(self.start, 0) if self.clock <= 8 else self.start
        self.tick("field_goal")
        if good:
            self.score[me] += 3
            self.add(me, team.kicker, field_goals=1, field_goal_tries=1, points=3, value=3 - start)
            if self.clock > 0 and not self.overtimes:
                self.kickoff(me)
            return
        spot = min(80, 100 - self.yl - 7)
        self.add(me, team.kicker, field_goal_tries=1, value=-self.worth_first(max(spot, 1)) - start)
        self.set_ball(1 - me, spot)

    def punt(self) -> None:
        net, td, kept = self.one_of(self.league.punts[(self.yl // 10,)])
        me, them, spot = self.ball, 1 - self.ball, self.yl - net
        self.say(f"punts, net {net}" + (", returned for a TOUCHDOWN" if td else ""))
        self.tick("punt")
        if td:
            returner = self.pick(self.teams[them].punt_returners)
            return self.touchdown(them, returner, return_tds=1, value=7 - self.worth_first(min(99, max(20, 100 - self.yl + 37))))
        if kept:
            return self.set_ball(me, spot)
        self.set_ball(them, 80 if spot <= 0 else 100 - spot)

    def touchdown(self, team: int, scorer: str, **stats) -> None:
        self.score[team] += 6
        self.add(team, scorer, points=6, **stats)
        self.clock -= 5
        if self.overtimes:
            return
        lead, late = self.score[team] - self.score[1 - team], self.period == 1 and self.clock <= 600
        if self.period == 1 and self.clock <= 0 and (lead > 0 or lead < -2):
            return
        kicker = self.teams[team]
        if late and lead in (-2, -5, -10, 1, 5):
            self.score[team] += 2 if self.random() < self.league.two_point else 0
        elif self.random() < self.league.extra_point:
            self.score[team] += 1
            self.add(team, kicker.kicker, extra_points=1, points=1)
        if self.clock > 0:
            self.kickoff(team)

    def safety(self) -> None:
        me = self.ball
        self.score[1 - me] += 2
        self.say("SAFETY")
        self.clock -= 5
        if self.clock > 0 and not self.overtimes:
            self.kickoff(me, back=15)
