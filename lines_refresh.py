"""'History' popover in the Props tab: add closing prop lines for finished games to data/history.parquet.

On click: finds finished NHL games not yet pulled (data/history_games.txt), pulls each game's lines 15 minutes
before puck drop from The Odds API historical endpoint (6 markets, US books; ~60 credits a game; stops if credits
would fall below 500,000), grades them with the same model and parameters as the backtest, keeps the DraftKings and
FanDuel main lines, and commits history.parquet, history_games.txt and player_games.parquet to GitHub main.
The commit is what makes it stick: Streamlit Cloud storage is wiped on reboot.

Secrets needed: ODDS_API_KEY (already used for live lines) and GITHUB_TOKEN (fine-grained token, this repo only,
Contents: read and write). Neither is ever shown.
"""
from __future__ import annotations

import base64
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

import nhl_data
import odds
import project as PJ

ROOT = Path(__file__).resolve().parent
REPO = "DaveSonnenberg/nhl-dashboard"
BRANCH = "main"
HIST, DONE, PG = "data/history.parquet", "data/history_games.txt", "data/player_games.parquet"
HBASE = "https://api.the-odds-api.com/v4/historical/sports/icehockey_nhl"
PRE_DROP = timedelta(minutes=15)
FLOOR = 500_000
CREDITS_PER_GAME = 10 * len(odds.MARKETS)
AUTHOR = {"name": "Dave Sonnenberg", "email": "DaveSonnenberg@users.noreply.github.com"}


def _secret(name: str) -> str | None:
    try:
        return st.secrets.get(name)
    except Exception:
        return None


def _iso(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _done() -> set[int]:
    try:
        return {int(x) for x in (ROOT / DONE).read_text().split()}
    except OSError:
        return set(pd.read_parquet(ROOT / HIST, columns=["game_id"]).game_id)


@st.cache_data(ttl=1800, show_spinner=False)
def _finished(since: str) -> pd.DataFrame:
    d0 = pd.Timestamp(since).date()
    s = nhl_data.schedule_range(d0, datetime.now(timezone.utc).date())
    return s[s.state.isin(nhl_data.DONE) & s.game_type.isin([2, 3])].reset_index(drop=True)


def missing() -> pd.DataFrame:
    done = _done()
    h = pd.read_parquet(ROOT / HIST, columns=["start"])
    since = (pd.Timestamp(h.start.max()) - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    G = _finished(since)
    return G[~G.game_id.isin(done)].sort_values("start").reset_index(drop=True)


# ---------------- GitHub (git data API)
def _gh(method: str, path: str, token: str, **kw):
    r = requests.request(method, f"https://api.github.com/repos/{REPO}/{path}", timeout=120,
                         headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                                  "X-GitHub-Api-Version": "2022-11-28"}, **kw)
    if r.status_code >= 400:
        raise RuntimeError(f"GitHub {method} {path.split('?')[0]} -> {r.status_code}: {r.text[:200]}")
    return r.json()


def _blob_sha(b: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def _sync(token: str) -> None:
    """Make the local data files match main (the running app's copy can be older than main)."""
    head = _gh("GET", f"git/ref/heads/{BRANCH}", token)["object"]["sha"]
    tree = _gh("GET", f"git/trees/{head}?recursive=1", token)["tree"]
    for p in (HIST, DONE, PG):
        e = next((x for x in tree if x["path"] == p), None)
        if e is None:
            continue
        local = (ROOT / p).read_bytes() if (ROOT / p).exists() else b""
        if _blob_sha(local) != e["sha"]:
            (ROOT / p).write_bytes(base64.b64decode(_gh("GET", f"git/blobs/{e['sha']}", token)["content"]))


def _commit(token: str, paths: list[str], message: str) -> str:
    head = _gh("GET", f"git/ref/heads/{BRANCH}", token)["object"]["sha"]
    base_tree = _gh("GET", f"git/commits/{head}", token)["tree"]["sha"]
    tree = []
    for p in paths:
        b = _gh("POST", "git/blobs", token, json={"content": base64.b64encode((ROOT / p).read_bytes()).decode(),
                                                  "encoding": "base64"})
        tree.append({"path": p, "mode": "100644", "type": "blob", "sha": b["sha"]})
    t = _gh("POST", "git/trees", token, json={"base_tree": base_tree, "tree": tree})
    c = _gh("POST", "git/commits", token, json={"message": message, "tree": t["sha"], "parents": [head], "author": AUTHOR})
    _gh("PATCH", f"git/refs/heads/{BRANCH}", token, json={"sha": c["sha"], "force": False})
    return c["sha"]


# ---------------- Odds API (historical)
def _hget(url: str, params: dict, state: dict) -> dict:
    for k in range(4):
        try:
            r = requests.get(url, params=params, timeout=30)
        except requests.RequestException:
            continue
        if r.status_code == 429:
            continue
        break
    else:
        raise RuntimeError("The Odds API did not answer after 4 tries")
    if r.status_code >= 400:
        raise RuntimeError(f"Odds API {r.status_code}: {r.text[:200]}")
    if r.headers.get("x-requests-remaining") is not None:
        state["remaining"] = float(r.headers["x-requests-remaining"])
    state["used"] += float(r.headers.get("x-requests-last") or 0)
    return r.json()


def pull(key: str, G: pd.DataFrame, progress=None) -> tuple[pd.DataFrame, dict]:
    """Closing lines (T-15) for each game in G. Returns wide rows: game_id, book, market, player_raw, line, over, under."""
    state = {"used": 0.0, "remaining": None, "unmatched": [], "pulled": [], "stop_reason": ""}
    G = G.assign(drop=pd.to_datetime(G.start, utc=True))
    G["snap"] = G["drop"] - PRE_DROP
    rows, k = [], 0
    for snap, slot in G.groupby("snap", sort=True):
        if state["remaining"] is not None and state["remaining"] - CREDITS_PER_GAME * len(slot) < FLOOR:
            state["stop_reason"] = f"credits would fall below {FLOOR:,}"
            break
        ev = _hget(f"{HBASE}/events", {"apiKey": key, "date": _iso(snap), "commenceTimeFrom": _iso(snap - pd.Timedelta(hours=1)),
                                       "commenceTimeTo": _iso(snap + pd.Timedelta(hours=3))}, state)
        by = {(odds.TEAMS.get(e["home_team"]), odds.TEAMS.get(e["away_team"])): e for e in ev.get("data", [])}
        for g in slot.itertuples():
            k += 1
            e = by.get((g.home, g.away))
            if e is None:
                state["unmatched"].append(f"{g.away}@{g.home}")
                continue
            d = _hget(f"{HBASE}/events/{e['id']}/odds", {"apiKey": key, "date": _iso(snap), "regions": "us",
                                                        "markets": ",".join(odds.MARKETS), "oddsFormat": "american"}, state)
            for bk in (d.get("data") or {}).get("bookmakers", []):
                for mk in bk.get("markets", []):
                    for oc in mk.get("outcomes", []):
                        side = str(oc.get("name", "")).lower()
                        if side in ("over", "under") and oc.get("point") is not None:
                            rows.append(dict(game_id=g.game_id, book=bk.get("title"), market=mk["key"],
                                             player_raw=oc.get("description", ""), line=float(oc["point"]), side=side,
                                             price=oc.get("price")))
            state["pulled"].append(int(g.game_id))
            if progress:
                progress(k, len(G), f"{g.away}@{g.home}", state)
    d = pd.DataFrame(rows)
    if d.empty:
        return d, state
    w = d.pivot_table(index=["game_id", "book", "market", "player_raw", "line"], columns="side", values="price",
                      aggfunc="first").reset_index()
    return w.dropna(subset=["over", "under"]), state


# ---------------- grading (same model, parameters and distributions as the backtest)
def project_played(pg: pd.DataFrame, ids: set) -> pd.DataFrame:
    """Pre-game projections for games already in pg (every feature uses only earlier games)."""
    import model as M
    P_S, P_G = dict(M.P, **PJ.PARAMS["skater"]), dict(M.P, **PJ.PARAMS["goalie"])
    parts = [("player_shots_on_goal", M.skater_proj(pg, P_S), "sog"), ("player_total_saves", M.goalie_proj(pg, P_G), "saves")]
    for mk, (_, st_) in PJ.MARKET.items():
        if st_ in PJ.STAT_OPP:
            parts.append((mk, M.skater_stat_proj(pg, st_, PJ.STAT_OPP[st_], **PJ.PARAMS["stats"][st_]), st_))
    past = PJ.team_starts(pg)
    out = []
    for mk, d, y in parts:
        d = PJ.apply_situation(d[d.game_id.isin(ids)], y, past)
        if y == "assists":
            d = d.assign(assists=d.points - d.goals)
        out.append(d.assign(market=mk, actual=d[y])[["game_id", "player_id", "name", "team", "opp", "pos", "market",
                                                      "proj", "actual", "season", "start"]])
    return pd.concat(out, ignore_index=True)


def grade(lines: pd.DataFrame, pg: pd.DataFrame) -> pd.DataFrame:
    """History rows (DK/FD main lines) for the pulled games, same columns as data/history.parquet."""
    ids = set(lines.game_id)
    proj = project_played(pg, ids)
    p = PJ.price(lines, proj, nhl_data.names())
    p = p[p.book.isin(["DraftKings", "FanDuel"])].merge(
        proj[["game_id", "player_id", "market", "actual", "season", "start"]], on=["game_id", "player_id", "market"])
    p["side"] = np.where(p.edge_under > 0, "under", "over")
    p["edge"] = p.edge_under.abs()
    p["res"] = np.where(p.actual > p.line, "over", np.where(p.actual < p.line, "under", "push"))
    price = np.where(p.side == "over", PJ.dec(p.over), PJ.dec(p.under))
    p["pnl"] = np.where(p.res == "push", 0.0, np.where(p.res == p.side, price - 1, -1.0))
    h = pd.read_parquet(ROOT / HIST)
    out = p[h.columns].copy()
    for c in ["line", "proj", "p_over", "nv_over", "edge", "pnl", "actual"]:
        out[c] = out[c].astype("float32")
    out["player_id"] = out.player_id.astype("int64")
    return out


def _n(x) -> str:
    return "—" if x is None else f"{int(x):,}"


# ---------------- the popover
def render(container) -> bool:
    """Popover in the Props control row. Returns True after a successful refresh (caller clears its caches)."""
    key, token = odds.api_key(), _secret("GITHUB_TOKEN")
    pop = container.popover("History", icon=":material/history:", width="stretch",
                            help="Add closing lines for finished games to the line history (U-O L10 DK, Track record).")
    with pop:
        if not key or not token:
            st.warning("Needs " + " and ".join(n for n, v in (("ODDS_API_KEY", key), ("GITHUB_TOKEN", token)) if not v)
                       + " in the app's Secrets.")
            return False
        try:
            G = missing()
        except Exception as e:
            st.error(f"Could not load the NHL schedule: {e}")
            return False
        if G.empty:
            st.caption("Line history is up to date: every finished game is in it.")
            if st.session_state.get("lr_result"):
                st.success(st.session_state["lr_result"])
            return False
        d0 = pd.Timestamp(G.start.min()).tz_convert("America/Chicago")
        d1 = pd.Timestamp(G.start.max()).tz_convert("America/Chicago")
        st.write(f"**{len(G)}** finished games not in the history ({d0:%b %d} – {d1:%b %d}) · "
                 f"about **{len(G) * CREDITS_PER_GAME + G.start.nunique():,} credits**.")
        if not st.button("Pull and save", type="primary", key="lr_go"):
            return False
        bar, line = st.progress(0.0), st.empty()

        def prog(k, n, game, s):
            bar.progress(min(k / max(n, 1), 1.0))
            line.caption(f"{k}/{n} · {game} · credits used {_n(s['used'])} · remaining {_n(s['remaining'])}")

        try:
            with st.spinner("Syncing data files from GitHub…"):
                _sync(token)
            G = missing()
            new, state = pull(key, G, prog)
            if state["stop_reason"]:
                st.warning(f"Pull stopped early: {state['stop_reason']}")
            pg, _ = nhl_data.player_games()
            with st.spinner("Grading…"):
                rows = grade(new, pg) if len(new) else pd.DataFrame()
            h = pd.read_parquet(ROOT / HIST)
            h = pd.concat([h, rows], ignore_index=True).drop_duplicates(["game_id", "player_id", "market", "book"], keep="last")
            h.to_parquet(ROOT / HIST, index=False)
            done = sorted(_done() | set(state["pulled"]))
            (ROOT / DONE).write_text("\n".join(str(x) for x in done) + "\n")
            base = pd.read_parquet(ROOT / PG)
            pg[base.columns].to_parquet(ROOT / PG, index=False)   # committed stats now include the new games
            with st.spinner("Saving to GitHub…"):
                sha = _commit(token, [HIST, DONE, PG],
                              f"Line history: add {len(state['pulled'])} games ({len(rows):,} graded DK/FD lines)")
        except Exception as e:
            st.error(f"Refresh failed: {e}")
            return False
        msg = (f"Added {len(state['pulled'])} games ({len(rows):,} graded DK/FD lines) · credits used {_n(state['used'])}, "
               f"remaining {_n(state['remaining'])} · saved to GitHub ({sha[:7]})."
               + (f" No Odds API event for: {', '.join(state['unmatched'])}" if state["unmatched"] else ""))
        st.session_state["lr_result"] = msg
        st.success(msg)
        _finished.clear()
        return True
