"""Game logs, lineup absences and opponent stats, all from boxscores (data/player_games + NHL API updates).

Absences: the NHL API has no injury report, so "out" means a regular who did not dress. A regular, for a
team and season: 5+ games for that team and average TOI of 14:00+ (forwards) or 17:00+ (defense), or a goalie
with 40%+ of the team's starts. He counts as out for a team game when he had already played for the team that
season and either played for it again later or is still with it (his latest game anywhere was for this team).
That covers injuries, illness, suspensions and healthy scratches alike; it cannot tell them apart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TOI_MIN = {"C": 14.0, "L": 14.0, "R": 14.0, "D": 17.0}
G_SHARE = 0.40


def team_games(pg: pd.DataFrame) -> pd.DataFrame:
    """One row per team-game: shots for/against, goals for/against."""
    t = pg.drop_duplicates(["game_id", "team"])[["game_id", "season", "game_type", "start", "team", "opp", "home",
                                                 "team_sog", "opp_sog", "home_score", "away_score"]].copy()
    t["gf"] = np.where(t.home, t.home_score, t.away_score)
    t["ga"] = np.where(t.home, t.away_score, t.home_score)
    tb = pg[pg.pos != "G"].groupby(["game_id", "team"]).blocks.sum().rename("tblk").reset_index()
    t = t.merge(tb.rename(columns={"team": "opp", "tblk": "blkd"}), on=["game_id", "opp"], how="left")
    t["att"] = t.team_sog + t.blkd            # shots that reached the net or were blocked
    return t.sort_values("start").reset_index(drop=True)


def _mmss(m: float) -> str:
    sec = int(round(m * 60))
    return f"{sec // 60}:{sec % 60:02d}"


def regulars(pg: pd.DataFrame, team: str, season: int) -> pd.DataFrame:
    s = pg[(pg.team == team) & (pg.season == season)]
    n_team = s.game_id.nunique()
    sk = s[(s.pos != "G") & (s.toi > 0)].groupby(["player_id"]).agg(
        name=("name", "last"), pos=("pos", "last"), gp=("game_id", "nunique"), toi=("toi", "mean"),
        first=("start", "min"), last=("start", "max")).reset_index()
    sk = sk[(sk.gp >= 5) & (sk.toi >= sk.pos.map(TOI_MIN).fillna(99))]
    gk = s[(s.pos == "G") & (s.starter == True)].groupby("player_id").agg(  # noqa: E712
        name=("name", "last"), pos=("pos", "last"), gp=("game_id", "nunique"), toi=("toi", "mean"),
        first=("start", "min"), last=("start", "max")).reset_index()
    gk = gk[gk.gp >= max(3, G_SHARE * n_team)]
    r = pd.concat([sk, gk], ignore_index=True)
    # still with the team: his latest game anywhere was for this team
    latest = pg[pg.player_id.isin(r.player_id)].sort_values("start").drop_duplicates("player_id", keep="last")
    r["still"] = r.player_id.map(latest.set_index("player_id").team) == team
    return r


def absences(pg: pd.DataFrame, team: str, season: int) -> dict[int, list[str]]:
    """game_id -> ['A. Matthews (C 20:15)', ...]: regulars who did not dress for that team game."""
    r = regulars(pg, team, season)
    games = pg[(pg.team == team) & (pg.season == season)].drop_duplicates("game_id")[["game_id", "start"]]
    dressed = set(zip(pg.loc[(pg.team == team) & (pg.season == season), "game_id"],
                      pg.loc[(pg.team == team) & (pg.season == season), "player_id"]))
    out = {}
    for g in games.itertuples():
        names = []
        for p in r.sort_values("toi", ascending=False).itertuples():
            if g.start > p.first and (g.start < p.last or p.still) and (g.game_id, p.player_id) not in dressed:
                names.append(f"{p.name} ({p.pos} {_mmss(p.toi)})" if p.pos != "G" else f"{p.name} (G)")
        out[g.game_id] = names
    return out


def last_game_out(pg: pd.DataFrame, team: str, season: int) -> list[str]:
    """Regulars who missed the team's most recent game (the flag for upcoming games)."""
    a = absences(pg, team, season)
    if not a:
        return []
    last = pg[(pg.team == team) & (pg.season == season)].sort_values("start").game_id.iloc[-1]
    return a.get(last, [])


# market -> (team-game column, label, whose column: the opponent's own or what it allowed, model note)
OPP_STAT = {
    "player_shots_on_goal": ("opp_sog", "SA/g", "Shots on goal the opponent allows per game"),
    "player_total_saves": ("team_sog", "SF/g", "Shots on goal the opponent takes per game (what the goalie faces)"),
    "player_blocked_shots": ("att", "Att/g", "Shot attempts the opponent gets on goal or blocked per game (more attempts, more to block)"),
    "player_points": ("ga", "GA/g", "Goals the opponent allows per game"),
    "player_assists": ("ga", "GA/g", "Goals the opponent allows per game"),
    "player_goals": ("ga", "GA/g", "Goals the opponent allows per game"),
}


def opp_allows(pg: pd.DataFrame, market: str, season: int, n: int = 10) -> pd.DataFrame:
    """Per team: last-n average of the market's opponent stat and its rank (1 = lowest = toughest for an over)."""
    col = OPP_STAT[market][0]
    t = team_games(pg)
    t = t[(t.season == season) & (t.game_type == 2)]
    a = t.groupby("team").tail(n).groupby("team")[col].mean().rename("val").reset_index()
    a["rank"] = a.val.rank(method="min").astype(int)
    a["n_teams"] = len(a)
    return a.set_index("team")


GRP = {"D": "D", "C": "C", "L": "W", "R": "W"}
GRP_LABEL = {"D": "D", "C": "C", "W": "wings"}


def shots_by_pos(pg: pd.DataFrame) -> pd.DataFrame:
    """Per team-game: shots on goal the team ALLOWED, split by the shooter's position (C, W = wings, D)."""
    sk = pg[(pg.pos != "G") & (pg.toi > 0)].assign(grp=lambda d: d.pos.map(GRP))
    a = sk.groupby(["game_id", "opp", "season", "game_type", "start", "grp"]).sog.sum().unstack("grp")
    a = a.reindex(columns=["C", "W", "D"]).fillna(0).reset_index().rename(columns={"opp": "team"})
    return a.sort_values("start").reset_index(drop=True)


def pos_allows(pg: pd.DataFrame, grp: str, season: int, n: int = 10) -> pd.DataFrame:
    """Per team: last-n average of shots allowed to one position group, and rank (1 = fewest)."""
    a = shots_by_pos(pg)
    a = a[(a.season == season) & (a.game_type == 2)]
    r = a.groupby("team").tail(n).groupby("team")[grp].mean().rename("val").reset_index()
    r["rank"] = r.val.rank(method="min").astype(int)
    r["n_teams"] = len(r)
    return r.set_index("team")
