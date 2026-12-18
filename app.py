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
RULE_MARKETS = ["player_total_saves", "player_blocked_shots", "player_shots_on_goal"]
SIGNAL_HELP = ("**BET under**: saves unders with edge ≥10% at DK or FD, and DK blocks unders with edge ≥5%. "
               "In the walk-forward backtest (closing lines, Oct 2023–Dec 2026, each season fit only on earlier ones) "
               "these returned +9.1% (1,065 bets, t=3.2) and +3.6% (3,964 bets, t=2.3). "
               "**Track under**: SOG unders with edge ≥10%: +1.5% at close (t=0.7), not proven; "
               "+2.1% when taken from the morning line, with the gain only in the last two seasons.")


def fmt_odds(a) -> str:
    return "" if pd.isna(a) else (f"+{int(a)}" if a > 0 else f"{int(a)}")


def fmt_line(line, price) -> str:
    return "" if pd.isna(line) else f"{line:g} / {fmt_odds(price)}"


# ==========================================================================
# Data
# ==========================================================================
@st.cache_data(ttl=3 * 3600, show_spinner="Projecting players…")
def projections(_pg: pd.DataFrame, pg_status: str, games: pd.DataFrame) -> pd.DataFrame:
    return PJ.project(_pg, games)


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
    f1, f2, f3, f4, f5, f6 = st.columns([1.3, 3.2, 1.1, 1.4, 1.6, 1], vertical_alignment="bottom")
    day = f1.selectbox("Date", days, format_func=lambda d: f"{d:%a %b %d}", key="pr_day")
    markets = f2.multiselect("Markets", list(PJ.MARKET), default=RULE_MARKETS, format_func=LABEL.get, key="pr_mk",
                             help="Points, assists and goals lost money in every backtest; shown for reference.")
    only = f3.toggle("Signals only", value=False, key="pr_only", help=SIGNAL_HELP)
    games = upcoming_games(ev[ev.day_ct == day]).reset_index(drop=True)
    gl = {r.game_id: f"{r.away}@{r.home}" for r in games.itertuples()}
    team = f4.selectbox("Game", ["All"] + list(gl.values()), key="pr_game")
    search = f5.text_input("Player", placeholder="search", key="pr_search")
    if f6.button("Lines ↻", help="Pull fresh lines (~6 credits a game). Lines are otherwise cached 30 minutes."):
        st.session_state.nonce += 1
        st.rerun()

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
    priced = PJ.price(lines, proj, nhl_data.names())
    bd = PJ.board(priced, proj)
    bd = recent_form(pg, nhl_data.history(), bd)
    bd = bd.merge(games[["game_id", "start"]], on="game_id")
    bd["time"] = pd.to_datetime(bd.start, utc=True).dt.tz_convert(CT).dt.strftime("%-I:%M")
    bd["game"] = bd.game_id.map(gl)

    v = bd[bd.market.isin(markets)]
    if only:
        v = v[v.signal != ""]
    if team != "All":
        v = v[v.game == team]
    if search:
        v = v[v.player_raw.str.contains(search, case=False) | v.name.str.contains(search, case=False)]
    v = v.sort_values(["signal", "edge"], ascending=[False, False])

    line_ref = v.dk_line.fillna(v.fd_line).fillna(v.best_line)
    t = pd.DataFrame({
        "Time": v.time, "Game": v.game, "Player": v.player_raw, "Tm": v.team, "Mkt": v.market.map(LABEL),
        "Proj": v.proj.round(2), "DK": [fmt_line(a, b) for a, b in zip(v.dk_line, v.dk_under)],
        "FD": [fmt_line(a, b) for a, b in zip(v.fd_line, v.fd_under)],
        "Best U": [f"{fmt_line(a, b)} {k}" if pd.notna(a) else "" for a, b, k in zip(v.best_line, v.best_under, v.best_book)],
        "P(U)": (1 - v.dk_p_over.fillna(v.fd_p_over)), "Edge U": v.edge, "Signal": v.signal,
        "L10": v.l10.round(1), "U-O L10 DK": v.l10_dk, "Books": v.n_books.astype("Int64"),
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

    def sig_style(col):
        return ["background-color: rgba(46,160,67,.35); font-weight: 600" if s.startswith("BET") else
                ("background-color: rgba(210,153,34,.30)" if s.startswith("Track") else "") for s in col]

    sty = (t.style.apply(shade, subset=["Proj"]).apply(sig_style, subset=["Signal"])
           .format({"Proj": "{:.2f}", "P(U)": "{:.0%}", "Edge U": lambda x: "" if pd.isna(x) else f"{x:+.0%}",
                    "L10": "{:.1f}"}, na_rep=""))
    n_bet, n_track = (v.signal.str.startswith("BET")).sum(), (v.signal.str.startswith("Track")).sum()
    st.caption(f"{len(games)} games · {len(t)} props · **{n_bet} BET**, {n_track} track · {status} · "
               f"Odds API credits left: {usage.get('remaining') or '—'}")
    sel = st.dataframe(sty, hide_index=True, width="stretch", height=min(35 * (len(t) + 1) + 3, 760),
                       on_select="rerun", selection_mode="single-row", key="pr_table",
                       column_config={
                           "Proj": st.column_config.NumberColumn(help="Model mean. Green = below the DK line (under lean), red = above."),
                           "Edge U": st.column_config.TextColumn(help="Model P(under) minus the book's no-vig P(under). "
                                                                 "Best of DK/FD (DK only for blocks)."),
                           "Signal": st.column_config.TextColumn(help=SIGNAL_HELP),
                           "U-O L10 DK": st.column_config.TextColumn(help="Last 10 closing DK lines for this player and market: unders-overs."),
                           "Best U": st.column_config.TextColumn(help="Best under price at the DK line (FD if no DK) across all books. "
                                                                 "Shopping added about +1.5 ROI points in the backtest."),
                       })
    st.caption("Saves: lines and projections assume the goalie the books list starts. **Confirm the starter before betting** "
               "(the backtest only graded confirmed starters). Click a row for the player's game log.")
    rows = sel.selection.rows if sel and sel.selection else []
    if rows:
        player_panel(v.iloc[rows[0]], pg)


def player_panel(r, pg: pd.DataFrame):
    hist = nhl_data.history()
    stat = STAT[r.market]
    g = pg[pg.player_id == r.player_id].sort_values("start").copy()
    g["assists"] = g.points - g.goals
    if r.pos == "G":
        g = g[g.starter == True]  # noqa: E712
    g = g.tail(15)
    h = hist[(hist.player_id == r.player_id) & (hist.market == r.market) & (hist.book == "DraftKings")]
    g = g.merge(h[["game_id", "line", "proj", "res"]], on="game_id", how="left")
    st.markdown(f"#### {r.player_raw} · {LABEL[r.market]} · proj {r.proj:.2f}"
                + (f" · projected TOI {r.toi_p:.1f}" if pd.notna(r.toi_p) else ""))
    log = pd.DataFrame({"Date": pd.to_datetime(g.start, utc=True).dt.tz_convert(CT).dt.strftime("%b %d"),
                        "Opp": np.where(g.home, "", "@") + g.opp, "TOI": g.toi.round(1), LABEL[r.market]: g[stat],
                        "DK line": g.line, "Proj then": g.proj.round(2), "Result": g.res.fillna("")})
    c1, c2 = st.columns([3, 2])
    c1.dataframe(log.iloc[::-1], hide_index=True, width="stretch")
    ch = log.assign(n=np.arange(len(log)))
    base = alt.Chart(ch).encode(x=alt.X("Date:N", sort=list(ch.Date), title=None))
    bars = base.mark_bar(opacity=.6).encode(y=alt.Y(f"{LABEL[r.market]}:Q", title=LABEL[r.market]))
    tick = base.mark_tick(color="#d62728", thickness=2, size=18).encode(y="DK line:Q")
    c2.altair_chart(bars + tick, width="stretch")
    c2.caption("Bars = actual; red ticks = DK closing line (where we have it).")


# ==========================================================================
# Track record tab
# ==========================================================================
def render_track():
    h = nhl_data.history()
    st.caption("Walk-forward backtest on closing lines (15 min before puck drop), DraftKings + FanDuel main lines. "
               "Each season's model was fit only on earlier seasons; 2023-24 is the clean holdout. "
               "Same model and parameters the Props tab uses.")
    rows, curves = [], []
    for mk, (lo, books, kind) in PJ.RULES.items():
        d = h[(h.market == mk) & (h.side == "under") & (h.edge >= lo) & h.book.isin(books)].sort_values("start")
        name = f"{LABEL[mk]} under, edge ≥{lo:.0%} ({'/'.join('DK' if b == 'DraftKings' else 'FD' for b in books)}) · {kind}"
        for s, x in list(d.groupby("season")) + [("All", d)]:
            lab = s if s == "All" else f"{str(s)[:4]}-{str(s)[6:]}"
            se = x.pnl.std() / np.sqrt(len(x)) if len(x) > 1 else np.nan
            rows.append(dict(Rule=name, Season=lab, Bets=len(x), Hit=x.win.mean() if "win" in x else (x.res == "under").mean(),
                             ROI=x.pnl.mean(), t=x.pnl.mean() / se if se else np.nan, Units=x.pnl.sum()))
        curves.append(d.assign(Rule=LABEL[mk], units=d.pnl.cumsum(), n=np.arange(1, len(d) + 1)))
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
