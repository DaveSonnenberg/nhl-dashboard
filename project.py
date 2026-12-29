"""Projections for upcoming games and pricing against live lines.

Same model, parameters and outcome distributions as the walk-forward backtest (data/params.json = the
parameters tuned on 2022-23 through 2025-26 for 2026-27). Upcoming games are added to the history as
placeholder rows; every feature uses only earlier games (shift(1)), so the placeholder values never feed in.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import model as M

PARAMS = json.loads((Path(__file__).parent / "data" / "params.json").read_text())
MARKET = {"player_shots_on_goal": ("SOG", "sog"), "player_total_saves": ("Saves", "saves"),
          "player_blocked_shots": ("Blocks", "blocks"), "player_points": ("Points", "points"),
          "player_assists": ("Assists", "assists"), "player_goals": ("Goals", "goals")}
STAT_OPP = {"blocks": "att", "points": "ga", "assists": "ga", "goals": "ga"}   # blocks: opponent SOG + its shots blocked
# Betting rules from the walk-forward backtest (unders, closing lines, Oct 2023 - Dec 2026):
#   one bet per player at DK, with home/away x back-to-back factors: saves u 10%+ +7.8% ROI, t=2.1 |
#   blocks u 5%+ +4.5%, t=2.9 (attempts + rink) | SOG u 10%+ +1.1%, t=0.4 (not proven; defensemen only +6.1%, t=1.3)
# Edge, P(under) and signals use the DraftKings line only (Dave bets at DK; other books are information).
RULES = {"player_total_saves": (0.10, ("DraftKings",), "BET"),
         "player_blocked_shots": (0.05, ("DraftKings",), "BET"),
         "player_shots_on_goal": (0.10, ("DraftKings",), "Track")}
ALIAS = {"Yegor Chinakhov": "Egor Chinakhov", "Nikita Grebyonkin": "Nikita Grebenkin"}  # book -> NHL spelling


def season_of(ts: pd.Timestamp) -> int:
    y = ts.year if ts.month >= 8 else ts.year - 1
    return y * 10000 + y + 1


def dec(a):
    a = np.asarray(a, dtype=float)
    return np.where(a > 0, 1 + a / 100, 1 + 100 / np.abs(a))


def norm(n: str) -> str:
    n = unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", n)


def key2(n: str) -> str:  # first initial + rest: 'Sebastian Aho' / 'S. Aho' -> 'saho'
    t = unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode().replace(".", " ").split()
    return norm(t[0][0] + "".join(t[1:])) if len(t) > 1 else norm(n)


def placeholder_rows(pg: pd.DataFrame, games: pd.DataFrame, active_days: int = 45) -> pd.DataFrame:
    """Every player whose most recent game (within active_days) was for one of the teams in `games`."""
    last = pg.sort_values("start").drop_duplicates("player_id", keep="last")
    rows = []
    for g in games.itertuples():
        start = pd.Timestamp(g.start)
        cutoff = (start - pd.Timedelta(days=active_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        for team, opp, home in ((g.home, g.away, True), (g.away, g.home, False)):
            p = last[(last.team == team) & (last.start >= cutoff)]
            rows.append(pd.DataFrame(dict(game_id=g.game_id, team=team, opp=opp, home=home, player_id=p.player_id.values,
                                          name=p.name.values, pos=p.pos.values, toi=np.where(p.pos == "G", np.nan, 1e-6),
                                          starter=np.where(p.pos == "G", True, None), season=season_of(start), game_type=2,
                                          start=g.start)))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def project(pg: pd.DataFrame, games: pd.DataFrame, sched: pd.DataFrame | None = None) -> pd.DataFrame:
    """Long table: game_id, player_id, name, team, opp, pos, market, proj, toi_p, rink, b2b, opp_b2b for upcoming games.
    sched: NHL schedule rows (game_type, start, home, away) so back-to-backs are known even if yesterday's stats lag."""
    ph = placeholder_rows(pg, games)
    if ph.empty:
        return pd.DataFrame()
    pg2 = pd.concat([pg, ph], ignore_index=True)
    ids = set(games.game_id)
    P_S, P_G = dict(M.P, **PARAMS["skater"]), dict(M.P, **PARAMS["goalie"])
    parts = [("player_shots_on_goal", M.skater_proj(pg2, P_S)), ("player_total_saves", M.goalie_proj(pg2, P_G))]
    for mk, (_, st) in MARKET.items():
        if st in STAT_OPP:
            parts.append((mk, M.skater_stat_proj(pg2, st, STAT_OPP[st], **PARAMS["stats"][st])))
    past = team_starts(pg, sched)
    out = []
    for mk, d in parts:
        d = apply_situation(d[d.game_id.isin(ids)], MARKET[mk][1], past)
        out.append(d.assign(market=mk, toi_p=d.get("toi_p"), rink=d.get("rink"))[
            ["game_id", "player_id", "name", "team", "opp", "pos", "market", "proj", "toi_p", "rink", "b2b", "opp_b2b"]])
    return pd.concat(out, ignore_index=True)


def match(lines: pd.DataFrame, proj: pd.DataFrame, names: pd.DataFrame) -> pd.DataFrame:
    """Attach player_id to each line: full name, then initial+last name, among players projected for that game."""
    ros = proj[["game_id", "player_id", "pos", "name"]].drop_duplicates(["game_id", "player_id"]).merge(
        names[["player_id", "full_name"]], on="player_id", how="left")
    ros["k"] = ros.full_name.fillna("").map(norm)
    ros["k2"] = ros.name.map(key2)
    L = lines.copy()
    L["player_raw"] = L.player_raw.replace(ALIAS)
    L["row"] = np.arange(len(L))
    L["k"], L["k2"] = L.player_raw.map(norm), L.player_raw.map(key2)
    e = L.merge(ros[["game_id", "k", "player_id", "pos"]], on=["game_id", "k"])
    f = L[~L.row.isin(e.row)].merge(ros[["game_id", "k2", "player_id", "pos"]], on=["game_id", "k2"])
    m = pd.concat([e, f], ignore_index=True)
    return m[(m.market == "player_total_saves") == (m.pos == "G")]


def price(lines: pd.DataFrame, proj: pd.DataFrame, names: pd.DataFrame) -> pd.DataFrame:
    """Model P(over) and edge for every matched main line (one per player/market/book)."""
    m = match(lines, proj, names).merge(proj[["game_id", "player_id", "market", "proj"]], on=["game_id", "player_id", "market"])
    m = m.sort_values("proj", ascending=False).drop_duplicates("row")       # same-name players: higher projection
    m["gap"] = (m.over.abs() - m.under.abs()).abs()
    m = m.sort_values("gap").drop_duplicates(["game_id", "player_id", "market", "book"])   # main line per book
    disp = PARAMS["disp"]
    p = np.empty(len(m))
    for mk, (_, y) in MARKET.items():
        i = (m.market == mk).values
        if not i.any():
            continue
        line, mu = np.floor(m.line.values[i]), m.proj.values[i]
        if y == "saves":
            p[i] = stats.norm.sf(m.line.values[i], mu, PARAMS["sres"])
        elif disp.get(y) is None:
            p[i] = stats.poisson.sf(line, mu)
        else:
            r = disp[y]
            p[i] = stats.nbinom.sf(line, r, r / (r + mu))
    m["p_over"] = p
    io, iu = 1 / dec(m.over), 1 / dec(m.under)
    m["nv_over"] = io / (io + iu)
    m["edge_under"] = m.nv_over - m.p_over
    return m


def board(priced: pd.DataFrame, proj: pd.DataFrame) -> pd.DataFrame:
    """One row per player/market: DK and FD main lines, best under across books, edge and rule signal."""
    key = ["game_id", "player_id", "market"]
    base = priced.drop_duplicates(key)[key + ["player_raw"]].merge(
        proj[key + ["name", "team", "opp", "pos", "proj", "toi_p", "rink", "b2b", "opp_b2b"]], on=key)
    for bk, tag in (("DraftKings", "dk"), ("FanDuel", "fd")):
        b = priced[priced.book == bk][key + ["line", "under", "over", "p_over", "edge_under"]]
        base = base.merge(b.rename(columns={c: f"{tag}_{c}" for c in ["line", "under", "over", "p_over", "edge_under"]}),
                          on=key, how="left")
    # best under: best price at the reference line (DK, else FD, else the most common line) across every book
    ref = base[key].assign(ref_line=base.dk_line.fillna(base.fd_line))
    common = priced.groupby(key).line.agg(lambda s: s.mode().iloc[0]).rename("common").reset_index()
    ref = ref.merge(common, on=key, how="left"); ref["ref_line"] = ref.ref_line.fillna(ref.common)
    bu = priced.merge(ref[key + ["ref_line"]], on=key)
    bu = bu[bu.line == bu.ref_line].assign(d=lambda x: dec(x.under)).sort_values("d", ascending=False).drop_duplicates(key)
    base = base.merge(bu[key + ["book", "line", "under"]].rename(columns={"book": "best_book", "line": "best_line",
                                                                           "under": "best_under"}), on=key, how="left")
    base["n_books"] = base.merge(priced.groupby(key).book.nunique().rename("n").reset_index(), on=key, how="left")["n"].values
    base["edge"] = base.dk_edge_under          # DraftKings line only
    sig = []
    for r in base.itertuples():
        rule = RULES.get(r.market)
        sig.append(f"{rule[2]} under" if rule and pd.notna(r.edge) and r.edge >= rule[0] else "")
    base["signal"] = sig
    return base


def distribution(market: str, mu: float) -> tuple[np.ndarray, np.ndarray]:
    """Outcome probabilities on whole numbers, same distributions the edges use."""
    y = MARKET[market][1]
    if y == "saves":
        sd = PARAMS["sres"]
        x = np.arange(max(0, int(mu - 3.5 * sd)), int(mu + 3.5 * sd) + 1)
        return x, stats.norm.cdf(x + 0.5, mu, sd) - stats.norm.cdf(x - 0.5, mu, sd)
    x = np.arange(0, max(4, int(mu * 3 + 4)))
    r = PARAMS["disp"].get(y)
    return x, (stats.poisson.pmf(x, mu) if r is None else stats.nbinom.pmf(x, r, r / (r + mu)))


# ---------------- schedule situation (home/away x back-to-back), fit walk-forward on earlier seasons
def _day(start) -> pd.Series:
    return (pd.to_datetime(pd.Series(start), utc=True) - pd.Timedelta(hours=10)).dt.normalize()


def situation(rows: pd.DataFrame, past: pd.DataFrame) -> pd.DataFrame:
    """rows: game_id, team, opp, home, start. past: team, start of every other known game (played or scheduled).
    Adds home_c, b2b (team played the previous day) and opp_b2b. Same definition as the backtest (src/context.py)."""
    # rows first: if the same game is listed again with another start time (Odds API vs NHL schedule), keep one per team-day
    allg = pd.concat([rows[["team", "start"]], past[["team", "start"]]], ignore_index=True)
    allg["day"] = _day(allg.start).values
    allg = allg.drop_duplicates(["team", "day"], keep="first")
    allg = allg.sort_values(["team", "start"]).reset_index(drop=True)
    allg["b2b"] = ((allg.day - allg.groupby("team").day.shift(1)).dt.days <= 1).astype(int)
    b = allg[["team", "start", "b2b"]]
    m = rows.merge(b, on=["team", "start"], how="left")
    m = m.merge(b.rename(columns={"team": "opp", "b2b": "opp_b2b"}), on=["opp", "start"], how="left")
    m["home_c"] = m.home.astype(bool).astype(int)
    m[["b2b", "opp_b2b"]] = m[["b2b", "opp_b2b"]].fillna(0).astype(int)
    return m


def apply_situation(d: pd.DataFrame, y: str, past: pd.DataFrame) -> pd.DataFrame:
    """Multiply projections by the fitted home/away x B2B x opponent-B2B factor for outcome y."""
    mult = PARAMS.get("ctx", {}).get(y)
    rows = d[["game_id", "team", "opp", "home", "start"]].drop_duplicates(["game_id", "team"])
    s = situation(rows, past)
    s["ctx_m"] = (s.home_c.astype(str) + "|" + s.b2b.astype(str) + "|" + s.opp_b2b.astype(str)).map(mult or {}).fillna(1.0)
    d = d.drop(columns=[c for c in ("ctx_m", "b2b", "opp_b2b") if c in d]).merge(
        s[["game_id", "team", "ctx_m", "b2b", "opp_b2b"]], on=["game_id", "team"], how="left")
    d["proj"] = d.proj * d.ctx_m.fillna(1.0)
    return d


def team_starts(pg: pd.DataFrame, sched: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every known team game start: played games in pg plus NHL schedule rows (covers yesterday if stats lag)."""
    t = pg.drop_duplicates(["game_id", "team"])[["team", "start"]]
    if sched is not None and len(sched):
        s = sched[sched.game_type.isin([2, 3])] if "game_type" in sched else sched
        t = pd.concat([t, s[["home", "start"]].rename(columns={"home": "team"}), s[["away", "start"]].rename(columns={"away": "team"})])
    return t.drop_duplicates()
