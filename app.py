"""NHL props dashboard.

Run locally:  ODDS_API_KEY=... streamlit run app.py   (on Streamlit Cloud the key goes in the app's Secrets)
Tabs: Props (today's projections vs live lines, with the backtested betting signals) · Track record.
Each tab has its own filters at the top; there is no sidebar.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import logs
import nhl_data
import odds
import project as PJ

st.set_page_config(page_title="NHL Props", page_icon="🏒", layout="wide", initial_sidebar_state="collapsed")
st.html("""<style>
.block-container {padding-top: 3.8rem; padding-bottom: 0.5rem;}
[data-testid="stTabs"] [data-baseweb="tab-list"] {margin-bottom: -0.6rem;}
</style>""")

CT = "America/Chicago"
LABEL = {k: v[0] for k, v in PJ.MARKET.items()}
STAT = {k: v[1] for k, v in PJ.MARKET.items()}
MARKET_ORDER = ["player_shots_on_goal", "player_total_saves", "player_blocked_shots",
                "player_points", "player_assists", "player_goals"]
SIGNAL_HELP = ("All signals use the DraftKings line. **BET under**: saves unders with edge ≥10% and blocks unders with edge ≥5%. "
               "In the walk-forward backtest (DK closing lines, Oct 2023–Dec 2026, each season fit only on earlier ones) "
               "these returned +7.8% (634 bets, t=2.1) and +4.5% (4,192 bets, t=2.9). "
               "**Track under**: SOG unders with edge ≥10%: +1.1% (1,400 bets, t=0.4), not proven. "
               "Defensemen only: +6.1% (446 bets, t=1.3); tracked, not a BET rule. "
               "Morning SOG lines added ~2 points, only in the last two seasons.")


def fmt_odds(a) -> str:
    return "" if pd.isna(a) else (f"+{int(a)}" if a > 0 else f"{int(a)}")


def fmt_line(line, price) -> str:
    return "" if pd.isna(line) else f"{line:g} / {fmt_odds(price)}"


# ==========================================================================
# Data
# ==========================================================================
@st.cache_data(ttl=3 * 3600, show_spinner="Projecting players…")
def projections(_pg: pd.DataFrame, pg_status: str, games: pd.DataFrame) -> pd.DataFrame:
    d0 = pd.Timestamp(games.start.min()).date()
    recent = nhl_data.nhl_game_ids(d0 - timedelta(days=3), d0)      # yesterday's games, even if their stats lag
    return PJ.project(_pg, games, recent)


def upcoming_games(ev: pd.DataFrame) -> pd.DataFrame:
    """Attach NHL game ids to Odds API events (synthetic negative ids if the NHL schedule can't be reached)."""
    d0, d1 = ev.day_ct.min(), ev.day_ct.max()
    ids = nhl_data.nhl_game_ids(d0, d1 + timedelta(days=1))
    g = ev.copy()
    g["game_id"] = -(np.arange(len(g)) + 1)
    if len(ids):
        m = g.reset_index().merge(ids, on=["home", "away"], suffixes=("", "_n"))
        m = m[(pd.to_datetime(m.start, utc=True) - pd.to_datetime(m.start_n, utc=True)).abs() < pd.Timedelta(hours=6)]
        g.loc[m["index"].values, "game_id"] = m["game_id_n"].values if "game_id_n" in m else m["game_id"].values
    return g


def recent_form(pg: pd.DataFrame, hist: pd.DataFrame, bd: pd.DataFrame) -> pd.DataFrame:
    """Last-10 average of the stat, and last-10 results vs the DK closing line (under-over)."""
    pg = pg.assign(assists=pg.points - pg.goals)
    played = pg[(pg.toi > 0) | (pg.pos == "G")]
    played = played[(played.pos != "G") | (played.starter == True)]  # noqa: E712  goalies: starts only
    last10 = played.sort_values("start").groupby("player_id").tail(10)
    avg = {mk: last10.groupby("player_id")[st].mean() for mk, st in STAT.items()}
    bd["l10"] = [avg[r.market].get(r.player_id, np.nan) for r in bd.itertuples()]
    dk = hist[hist.book == "DraftKings"].sort_values("start").groupby(["player_id", "market"]).tail(10)
    rec = dk.groupby(["player_id", "market"]).res.agg(lambda s: f"{(s == 'under').sum()}-{(s == 'over').sum()}")
    bd["l10_dk"] = [rec.get((r.player_id, r.market), "") for r in bd.itertuples()]
    return bd


# ==========================================================================
# Props tab
# ==========================================================================
@st.cache_data(ttl=3 * 3600, show_spinner=False)
def team_absences(_pg: pd.DataFrame, pg_status: str, team: str, season: int) -> dict:
    return logs.absences(_pg, team, season)


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def pos_table(_pg: pd.DataFrame, pg_status: str, grp: str, season: int) -> pd.DataFrame:
    return logs.pos_allows(_pg, grp, season)


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def opp_table(_pg: pd.DataFrame, pg_status: str, market: str, season: int) -> pd.DataFrame:
    return logs.opp_allows(_pg, market, season)


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def short(names: list[str]) -> str:
    """'A. Matthews (C 20:15)' -> 'A. Matthews (C)' for the Flags column."""
    return ", ".join(n.split(" (")[0] + " (" + n.split(" (")[1].split(" ")[0].rstrip(")") + ")" if " (" in n else n
                     for n in names)


def flags(r, last_out: dict, pg_last_team_game: dict) -> str:
    f = []
    sit = [t for t, on in (("B2B", getattr(r, "b2b", 0) == 1), (f"{r.opp} B2B", getattr(r, "opp_b2b", 0) == 1)) if on]
    if sit:
        f.append(" · ".join(sit))
    if r.market == "player_blocked_shots" and pd.notna(getattr(r, "rink", None)) and abs(r.rink - 1) >= 0.03:
        f.append(f"rink {r.rink - 1:+.0%} blocks")
    own = [n for n in last_out.get(r.team, []) if not n.startswith(r.name + " (")]
    if r.player_id in pg_last_team_game.get("missed", set()):
        f.append("missed last game")
    if own:
        f.append("out: " + short(own))
    opp = last_out.get(r.opp, [])
    if opp:
        f.append(f"{r.opp} out: " + short(opp))
    return " · ".join(f)


def render_props():
    key = odds.api_key()
    if not key:
        st.error("No ODDS_API_KEY in the app's Secrets (or environment).")
        return
    st.session_state.setdefault("nonce", 0)
    try:
        ev = odds.events(key, st.session_state.nonce)
    except Exception as e:
        st.error(f"Couldn't load games from The Odds API: {e}")
        return
    now = datetime.now(timezone.utc)
    ev = ev[pd.to_datetime(ev.start, utc=True) > now] if len(ev) else ev
    if ev.empty:
        st.info("No upcoming NHL games listed.")
        return

    days = sorted(ev.day_ct.unique())
    f1, f2, f3, f4, f5, f6, f7 = st.columns([1.3, 4.2, 1.1, 1.4, 1.5, 1, 1.1], vertical_alignment="bottom")
    day = f1.selectbox("Date", days, format_func=lambda d: f"{d:%a %b %d}", key="pr_day")
    market = f2.segmented_control("Market", MARKET_ORDER, default=MARKET_ORDER[0], format_func=LABEL.get,
                                  key="pr_mk", help="Points, assists and goals lost money in every backtest; shown for reference.")
    market = market or MARKET_ORDER[0]
    only = f3.toggle("Signals only", value=False, key="pr_only", help=SIGNAL_HELP)
    games = upcoming_games(ev[ev.day_ct == day]).reset_index(drop=True)
    gl = {r.game_id: f"{r.away}@{r.home}" for r in games.itertuples()}
    game = f4.selectbox("Game", ["All"] + list(gl.values()), key="pr_game")
    search = f5.text_input("Player", placeholder="search", key="pr_search")
    if f6.button("Lines ↻", help="Pull fresh lines (~6 credits a game). Lines are otherwise cached 30 minutes."):
        st.session_state.nonce += 1
        st.rerun()
    import lines_refresh
    if lines_refresh.render(f7):
        nhl_data.history.clear()
        nhl_data.player_games.clear()
        nhl_data.player_pos.clear()

    pg, status = nhl_data.player_games()
    proj = projections(pg, status, games[["game_id", "start", "home", "away"]])
    try:
        lines, usage = odds.props(key, tuple(games.event_id), st.session_state.nonce)
    except Exception as e:
        st.error(f"Couldn't load prop lines: {e}")
        return
    if lines.empty or proj.empty:
        st.info("No prop lines posted yet for these games.")
        return
    lines = lines.merge(games[["event_id", "game_id"]], on="event_id")
    lines = lines[lines.market == market]
    if lines.empty:
        st.info(f"No {LABEL[market]} lines posted yet for these games.")
        return
    season = PJ.season_of(pd.Timestamp(games.start.iloc[0]))
    priced = PJ.price(lines, proj, nhl_data.names())
    bd = PJ.board(priced, proj)
    bd = recent_form(pg, nhl_data.history(), bd)
    bd = bd.merge(games[["game_id", "start"]], on="game_id")
    bd["time"] = pd.to_datetime(bd.start, utc=True).dt.tz_convert(CT).dt.strftime("%-I:%M")
    bd["game"] = bd.game_id.map(gl)

    # flags: regulars out of each team's most recent game; players who missed their team's last game
    teams = sorted(set(games.home) | set(games.away))
    last_out, missed = {}, set()
    for tm in teams:
        a = team_absences(pg, status, tm, season)
        tg = pg[(pg.team == tm) & (pg.season == season)]
        if len(tg):
            last_gid = tg.sort_values("start").game_id.iloc[-1]
            last_out[tm] = a.get(last_gid, [])
            last_team = pg.sort_values("start").drop_duplicates("player_id", keep="last")
            ids = set(last_team[(last_team.team == tm)].player_id) - set(tg[tg.game_id == last_gid].player_id)
            missed |= ids
    bd["flag_txt"] = [flags(r, last_out, {"missed": missed}) for r in bd.itertuples()]
    ot = opp_table(pg, status, market, season)
    od = pos_table(pg, status, "D", season) if market == "player_shots_on_goal" else None
    bd["opp_txt"] = [(f"{o} D {od.val[o]:.1f} ({ordinal(int(od['rank'][o]))})" if od is not None and pos == "D" and o in od.index
                      else f"{o} {ot.val[o]:.1f} ({ordinal(int(ot['rank'][o]))})" if o in ot.index else o)
                     for o, pos in zip(bd.opp, bd.pos)]

    v = bd
    if only:
        v = v[v.signal != ""]
    if game != "All":
        v = v[v.game == game]
    if search:
        v = v[v.player_raw.str.contains(search, case=False) | v.name.str.contains(search, case=False)]
    v = v.sort_values("edge", ascending=False).reset_index(drop=True)

    line_ref = v.dk_line.fillna(v.fd_line).fillna(v.best_line)
    t = pd.DataFrame({
        "Time": v.time, "Game": v.game, "Player": v.player_raw, "Pos": v.pos, "Opp": v.opp_txt,
        "Proj": v.proj.round(2), "DK": [fmt_line(a, b) for a, b in zip(v.dk_line, v.dk_under)],
        "FD": [fmt_line(a, b) for a, b in zip(v.fd_line, v.fd_under)],
        "Best U": [f"{fmt_line(a, b)} {k}" if pd.notna(a) else "" for a, b, k in zip(v.best_line, v.best_under, v.best_book)],
        "P(U)": (1 - v.dk_p_over), "Edge U": v.edge,
        "L10": v.l10.round(1), "U-O L10 DK": v.l10_dk, "Flags": v["flag_txt"],
    })
    diff = (v.proj - line_ref).values

    def shade(col):
        lim = np.nanmax(np.abs(diff)) if np.isfinite(diff).any() else 1
        out = []
        for d in diff:
            if not np.isfinite(d):
                out.append("")
                continue
            a = min(abs(d) / (lim or 1), 1) * 0.55
            out.append(f"background-color: rgba(46,160,67,{a:.2f})" if d < 0 else f"background-color: rgba(218,54,51,{a:.2f})")
        return out

    def edge_style(col):
        return ["background-color: rgba(46,160,67,.40); font-weight: 600" if s.startswith("BET") else
                ("background-color: rgba(210,153,34,.35)" if s.startswith("Track") else "") for s in v.signal]

    sty = (t.style.apply(shade, subset=["Proj"]).apply(edge_style, subset=["Edge U"])
           .format({"Proj": "{:.2f}", "P(U)": "{:.0%}", "Edge U": lambda x: "" if pd.isna(x) else f"{x:+.0%}",
                    "L10": "{:.1f}"}, na_rep=""))
    n_bet, n_track = (v.signal.str.startswith("BET")).sum(), (v.signal.str.startswith("Track")).sum()
    rule = PJ.RULES.get(market)
    rule_txt = (f"**{n_bet} BET**" if rule and rule[2] == "BET" else f"{n_track} track") if rule else "no betting rule for this market"
    st.caption(f"{len(games)} games · {len(t)} {LABEL[market]} props · {rule_txt} · {status} · "
               f"Odds API credits left: {usage.get('remaining') or '—'}")
    opp_help = logs.OPP_STAT[market][2] + ", last 10 games (rank of 32: 1st = fewest). Click for the opponent's games."
    if market == "player_shots_on_goal":
        opp_help += (" Defensemen: shots the opponent allows to defensemen only ('D'). Teams' share of shots allowed to "
                     "D is a stable trait and the SOG projection now adjusts D-men for it; forwards showed no such effect.")
    event = st.dataframe(sty, hide_index=True, width="stretch", height=min(35 * (len(t) + 1) + 3, 720),
                         on_select="rerun", selection_mode=["single-row", "single-cell"], key=f"pr_table_{market}",
                         column_config={
                             "Player": st.column_config.TextColumn(help="Click a name for his last 10 games."),
                             "Pos": st.column_config.TextColumn(width=45, help="C, L (left wing), R (right wing), D, G"),
                             "Opp": st.column_config.TextColumn(help=opp_help),
                             "Proj": st.column_config.NumberColumn(help="Model mean. Green = below the DK line (under lean), red = above."),
                             "P(U)": st.column_config.NumberColumn(help="Model probability the player goes under the DraftKings line."),
                             "Edge U": st.column_config.TextColumn(help="Model P(under) minus DraftKings' no-vig P(under), at the DK line. "
                                                                   "Blank when DK has no line (FD and Best U are shown for information). Green = BET signal, amber = Track. " + SIGNAL_HELP),
                             "U-O L10 DK": st.column_config.TextColumn(help="Last 10 closing DK lines for this player and market: "
                                                                       "unders-overs. Click for the lines and results."),
                             "Best U": st.column_config.TextColumn(help="Best under price at the DK line (FD if no DK) across all books. "
                                                                   "Shopping added about +1.5 ROI points in the backtest."),
                             "Flags": st.column_config.TextColumn(width=380, help=(
                                 "Injuries and lineup: regulars who did not dress for each team's most recent game "
                                 "(forwards 14:00+ TOI, defense 17:00+, goalies with 40%+ of starts; from boxscores, so it can't "
                                 "tell injury from a scratch). 'missed last game' = this player didn't play his team's last game. "
                                 "'B2B' / 'OPP B2B' = that team played yesterday (already in the projection: back-to-back teams score less "
                                 "and defend more, most on the road). "
                                 "Blocks: 'rink ±x%' = this arena's scorekeepers record that many more/fewer blocks than average "
                                 "(already in the projection).")),
                         })
    if market == "player_total_saves":
        st.caption("Saves: lines and projections assume the goalie the books list starts. **Confirm the starter before betting** "
                   "(the backtest only graded confirmed starters).")

    sel = event.selection if event is not None and hasattr(event, "selection") else {}
    rows, cells = list(sel.get("rows", [])), list(sel.get("cells", []))
    token = None
    if cells:
        i, col = cells[0]
        if col == "Opp":
            token = ("opp", market, v.iloc[i].opp, v.iloc[i].game_id)
        elif col == "U-O L10 DK":
            token = ("lines", market, v.iloc[i].player_id)
        elif col == "Player":
            token = ("player", market, v.iloc[i].player_id)
    elif rows:
        i, token = rows[0], ("player", market, v.iloc[rows[0]].player_id)
    if token is None:
        st.session_state["pr_last_open"] = None
    elif st.session_state.get("pr_last_open") != token:
        st.session_state["pr_last_open"] = token
        r = v.iloc[i]
        if token[0] == "player":
            player_window(r, pg, status, season)
        elif token[0] == "lines":
            lines_window(r, pg)
        else:
            opp_window(r, pg, status, season)


def _ou_color(col):
    return ["background-color: rgba(46,160,67,.30)" if x == "U" else
            "background-color: rgba(218,54,51,.30)" if x == "O" else "" for x in col]


def _ou(actual, line):
    return "" if pd.isna(line) or pd.isna(actual) else ("U" if actual < line else ("O" if actual > line else "P"))


@st.dialog("Player", width="large")
def player_window(r, pg: pd.DataFrame, status: str, season: int):
    stat, hist = STAT[r.market], nhl_data.history()
    st.markdown(f"### {r.player_raw}  \n{r.pos} · {r.team} vs **{r.opp}** · {LABEL[r.market]}")
    ln = r.dk_line
    pu = 1 - r.dk_p_over
    st.markdown(f"Projection **{r.proj:.2f}**" + (f" · projected TOI {r.toi_p:.1f} min" if pd.notna(r.toi_p) else "")
                + (f" · line **{ln:g}** · model P(under) **{pu:.0%}** · edge **{r.edge:+.0%}**" if pd.notna(ln) else ""))
    if r["flag_txt"]:
        st.caption(r["flag_txt"])
    g = pg[pg.player_id == r.player_id].sort_values("start").copy()
    if r.pos == "G":
        g = g[g.starter == True]  # noqa: E712
    else:
        g = g[g.toi > 0]
    g = g.tail(10).iloc[::-1]
    h = hist[(hist.player_id == r.player_id) & (hist.market == r.market) & (hist.book == "DraftKings")]
    g = g.merge(h[["game_id", "line"]], on="game_id", how="left")
    outs = {}
    for (tm, ss) in set(zip(g.team, g.season)):
        outs[(tm, ss)] = team_absences(pg, status, tm, int(ss))
    log = pd.DataFrame({"Date": pd.to_datetime(g.start, utc=True).dt.tz_convert(CT).dt.strftime("%b %d").values,
                        "Opp": (np.where(g.home, "", "@") + g.opp).values, "TOI": [logs._mmss(x) if pd.notna(x) else "" for x in g.toi]})
    if r.pos == "G":
        log["SA"], log["Saves"], log["GA"] = g.shots_against.values, g.saves.values, g.goals_against.values
        log["Sv%"] = (g.saves / g.shots_against).values
    else:
        log["SOG"], log["G"], log["A"], log["P"], log["Blk"] = (g.sog.values, g.goals.values, (g.points - g.goals).values,
                                                                 g.points.values, g.blocks.values)
    log["DK line"] = g.line.values
    log["O/U"] = [_ou(a, b) for a, b in zip(g[stat] if stat != "assists" else g.points - g.goals, g.line)]
    log["Teammates out"] = [", ".join(n for n in outs[(tm, int(ss))].get(gid, []) if not n.startswith(r["name"] + " ("))
                            or "—" for tm, ss, gid in zip(g.team, g.season, g.game_id)]
    hi = {"sog": "SOG", "saves": "Saves", "blocks": "Blk", "points": "P", "assists": "A", "goals": "G"}[stat]
    for c in ("SOG", "G", "A", "P", "Blk", "SA", "Saves", "GA"):
        if c in log:
            log[c] = pd.to_numeric(log[c]).round().astype("Int64")
    if "Sv%" in log:
        log["Sv%"] = [f"{x:.3f}".lstrip("0") if pd.notna(x) else "" for x in log["Sv%"]]
    log["DK line"] = [f"{x:g}" if pd.notna(x) else "" for x in log["DK line"]]
    sty = (log.style
           .apply(_ou_color, subset=["O/U"])
           .set_properties(subset=[hi], **{"font-weight": "700", "background-color": "rgba(59,130,246,.12)"}))
    st.markdown("**Last 10 games**" + (" (starts)" if r.pos == "G" else ""))
    st.dataframe(sty, hide_index=True, width="stretch", height=35 * (len(log) + 1) + 3,
                 column_config={"Teammates out": st.column_config.TextColumn(width=420, help=(
                     "Team regulars who did not dress that game (forwards 14:00+ TOI, defense 17:00+, goalies with 40%+ "
                     "of starts that season), with their average TOI."))})
    if pd.notna(ln):
        x, p = PJ.distribution(r.market, float(r.proj))
        ch = pd.DataFrame({"x": x, "p": p, "side": np.where(x > ln, "Over", "Under")})
        bars = alt.Chart(ch).mark_bar().encode(
            x=alt.X("x:Q", title=LABEL[r.market]), y=alt.Y("p:Q", title="Probability", axis=alt.Axis(format="%")),
            color=alt.Color("side:N", scale=alt.Scale(domain=["Under", "Over"], range=["#22c55e", "#94a3b8"]), legend=None),
            tooltip=[alt.Tooltip("x:Q"), alt.Tooltip("p:Q", format=".1%")])
        rule = alt.Chart(pd.DataFrame({"x": [ln]})).mark_rule(color="#ef4444", strokeWidth=2).encode(x="x:Q")
        st.markdown("**Model distribution** (red = line)")
        st.altair_chart((bars + rule).properties(height=200), width="stretch")


@st.dialog("Last 10 vs DraftKings", width="medium")
def lines_window(r, pg: pd.DataFrame):
    hist = nhl_data.history()
    h = hist[(hist.player_id == r.player_id) & (hist.market == r.market) & (hist.book == "DraftKings")]
    h = h.sort_values("start").tail(10).iloc[::-1]
    st.markdown(f"**{r.player_raw}** · {LABEL[r.market]} · DraftKings closing line (15 min before puck drop)")
    if h.empty:
        st.caption("No DraftKings lines on file for this player and market.")
        return
    opp = pg[pg.player_id == r.player_id].set_index("game_id")
    t = pd.DataFrame({"Date": pd.to_datetime(h.start, utc=True).dt.tz_convert(CT).dt.strftime("%b %d").values,
                      "Opp": [("" if opp.home.get(gid, True) else "@") + str(opp.opp.get(gid, "")) for gid in h.game_id],
                      "Line": [f"{x:g}" for x in h.line], "Under": [fmt_odds(x) for x in h.under],
                      "Actual": pd.Series(h.actual.values).round().astype("Int64"),
                      "+/-": (h.actual - h.line).values, "O/U": [_ou(a, b) for a, b in zip(h.actual, h.line)],
                      "Proj then": h.proj.round(2).values})
    st.caption(f"Last 10: {(t['O/U'] == 'U').sum()} under, {(t['O/U'] == 'O').sum()} over"
               f" · lines on file through {pd.Timestamp(hist.start.max()).tz_convert(CT):%b %d}")
    t["+/-"] = [f"{x:+.1f}" for x in t["+/-"]]
    t["Proj then"] = [f"{x:.2f}" if pd.notna(x) else "" for x in t["Proj then"]]
    sty = (t.style
           .apply(_ou_color, subset=["O/U"]))
    st.dataframe(sty, hide_index=True, width="stretch", height=35 * (len(t) + 1) + 3)


@st.dialog("Opponent", width="large")
def opp_window(r, pg: pd.DataFrame, status: str, season: int):
    col, lab, note = logs.OPP_STAT[r.market]
    tg = logs.team_games(pg)
    s = tg[(tg.team == r.opp) & (tg.season == season)]
    last = s.tail(10).iloc[::-1]
    ot = logs.opp_allows(pg, r.market, season)
    st.markdown(f"### {r.opp} · last 10 games")
    if r.opp in ot.index:
        st.markdown(f"{note}: **{ot.val[r.opp]:.1f}** last 10 ({ordinal(int(ot['rank'][r.opp]))} of {ot.n_teams.iloc[0]}, "
                    f"1st = fewest) · season {s[col].mean():.1f} · league {tg[(tg.season == season)][col].mean():.1f}")
    outs = team_absences(pg, status, r.opp, season)
    t = pd.DataFrame({"Date": pd.to_datetime(last.start, utc=True).dt.tz_convert(CT).dt.strftime("%b %d").values,
                      "vs": (np.where(last.home, "", "@") + last.opp).values,
                      "SF": last.team_sog.values, "SA": last.opp_sog.values, "GF": last.gf.values, "GA": last.ga.values,
                      f"{r.opp} out": [", ".join(outs.get(g, [])) or "—" for g in last.game_id]})
    if r.market == "player_shots_on_goal":
        sp = logs.shots_by_pos(pg)
        sp_s = sp[(sp.team == r.opp) & (sp.season == season)]
        lg = sp[(sp.season == season) & (sp.game_type == 2)][["C", "W", "D"]].sum()
        lg_sh = lg / lg.sum()
        l10 = sp_s.tail(10)[["C", "W", "D"]].sum(); l10_sh = l10 / max(l10.sum(), 1)
        ss = sp_s[["C", "W", "D"]].sum(); ss_sh = ss / max(ss.sum(), 1)
        st.markdown("Share of shots allowed by position · last 10 / season / league: " + " · ".join(
            f"**{logs.GRP_LABEL[k]}** {l10_sh[k]:.0%} / {ss_sh[k]:.0%} / {lg_sh[k]:.0%}" for k in ["C", "W", "D"]))
        pos = sp_s.set_index("game_id")
        for k, lab in (("C", "SA C"), ("W", "SA W"), ("D", "SA D")):
            t.insert(t.columns.get_loc("GF"), lab, [int(pos[k].get(g, 0)) for g in last.game_id])
    if col == "att":
        t.insert(t.columns.get_loc("SA"), "Blkd", last.blkd.astype("Int64").values)
        t.insert(t.columns.get_loc("SA"), "Att", last.att.astype("Int64").values)
    hi = {"opp_sog": "SA", "team_sog": "SF", "ga": "GA", "att": "Att"}[col]
    sty = t.style.set_properties(subset=[hi], **{"font-weight": "700", "background-color": "rgba(59,130,246,.12)"})
    st.dataframe(sty, hide_index=True, width="stretch", height=35 * (len(t) + 1) + 3,
                 column_config={f"{r.opp} out": st.column_config.TextColumn(width=420)})
    st.caption("SF/SA = shots on goal for/against (SA C / W / D = shots allowed to centers, wings, defensemen), "
               "Blkd = its shots that were blocked, Att = SF + Blkd, GF/GA = goals. Highlighted = the stat the model's opponent factor uses for "
               f"{LABEL[r.market]}. Out = {r.opp} regulars who did not dress (boxscores; injury or scratch).")



# ==========================================================================
# Track record tab
# ==========================================================================
def render_track():
    h = nhl_data.history()
    # one bet per player and game: the DraftKings line, FanDuel only if DK had none (rules that allow FD)
    h = h.assign(_bk=h.book.map({"DraftKings": 0, "FanDuel": 1}))
    st.caption("Walk-forward backtest on closing lines (15 min before puck drop), one bet per player and game at the DraftKings "
               "main line. "
               "Each season's model was fit only on earlier seasons; 2023-24 is the clean holdout. "
               "Same model and parameters the Props tab uses.")
    rows, curves = [], []
    for mk, (lo, books, kind) in PJ.RULES.items():
        d = h[(h.market == mk) & h.book.isin(books)].sort_values("_bk").drop_duplicates(["game_id", "player_id"])
        d = d[(d.side == "under") & (d.edge >= lo)].sort_values("start")
        name = f"{LABEL[mk]} under, edge ≥{lo:.0%} ({'/'.join('DK' if b == 'DraftKings' else 'FD' for b in books)}) · {kind}"
        for s, x in list(d.groupby("season")) + [("All", d)]:
            lab = s if s == "All" else f"{str(s)[:4]}-{str(s)[6:]}"
            se = x.pnl.std() / np.sqrt(len(x)) if len(x) > 1 else np.nan
            rows.append(dict(Rule=name, Season=lab, Bets=len(x), Hit=x.win.mean() if "win" in x else (x.res == "under").mean(),
                             ROI=x.pnl.mean(), t=x.pnl.mean() / se if se else np.nan, Units=x.pnl.sum()))
        curves.append(d.assign(Rule=LABEL[mk], units=d.pnl.cumsum(), n=np.arange(1, len(d) + 1)))
    pos = nhl_data.player_pos()
    d = h[(h.market == "player_shots_on_goal") & (h.book == "DraftKings")].drop_duplicates(["game_id", "player_id"])
    d = d[(d.side == "under") & (d.edge >= .10)]
    d = d[d.player_id.map(pos) == "D"].sort_values("start")
    for s, x in list(d.groupby("season")) + [("All", d)]:
        lab = s if s == "All" else f"{str(s)[:4]}-{str(s)[6:]}"
        se = x.pnl.std() / np.sqrt(len(x)) if len(x) > 1 else np.nan
        rows.append(dict(Rule="SOG under, edge ≥10% (DK), defensemen only · Track", Season=lab, Bets=len(x),
                         Hit=(x.res == "under").mean(), ROI=x.pnl.mean(), t=x.pnl.mean() / se if se else np.nan, Units=x.pnl.sum()))
    curves.append(d.assign(Rule="SOG (D only)", units=d.pnl.cumsum(), n=np.arange(1, len(d) + 1)))
    t = pd.DataFrame(rows)
    st.dataframe(t.style.format({"Hit": "{:.1%}", "ROI": "{:+.1%}", "t": "{:.1f}", "Units": "{:+.1f}"}),
                 hide_index=True, width="stretch", height=35 * (len(t) + 1) + 3)
    c = pd.concat(curves)
    c["date"] = pd.to_datetime(c.start, utc=True).dt.tz_convert(CT).dt.date
    st.altair_chart(alt.Chart(c).mark_line().encode(
        x=alt.X("date:T", title=None), y=alt.Y("units:Q", title="Cumulative units (1u flat bets)"),
        color=alt.Color("Rule:N", legend=alt.Legend(orient="top", title=None))).properties(height=320),
        width="stretch")
    st.markdown("**Line timing** (same bets taken earlier vs at close): saves and blocks gain nothing by betting early. "
                "SOG unders gained about +2.2 points from the 10am line (SE 0.5), but only in 2025-26 and 2026-27.")


tab_props, tab_track = st.tabs(["Props", "Track record"])
with tab_props:
    render_props()
with tab_track:
    render_track()
st.caption("Data: NHL API (stats) · The Odds API (lines). Model: TOI × shrunk per-minute rate × opponent; "
           "parameters from the walk-forward fit for 2026-27.")
