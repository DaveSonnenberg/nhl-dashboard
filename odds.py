"""Live NHL player-prop lines from The Odds API. ~6 credits per game per refresh (6 markets x 1 region)."""
from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

BASE = "https://api.the-odds-api.com/v4/sports/icehockey_nhl"
MARKETS = ["player_shots_on_goal", "player_total_saves", "player_blocked_shots",
           "player_points", "player_assists", "player_goals"]
TEAMS = {
    "Anaheim Ducks": "ANA", "Arizona Coyotes": "ARI", "Boston Bruins": "BOS", "Buffalo Sabres": "BUF",
    "Calgary Flames": "CGY", "Carolina Hurricanes": "CAR", "Chicago Blackhawks": "CHI", "Colorado Avalanche": "COL",
    "Columbus Blue Jackets": "CBJ", "Dallas Stars": "DAL", "Detroit Red Wings": "DET", "Edmonton Oilers": "EDM",
    "Florida Panthers": "FLA", "Los Angeles Kings": "LAK", "Minnesota Wild": "MIN", "Montréal Canadiens": "MTL",
    "Montreal Canadiens": "MTL", "Nashville Predators": "NSH", "New Jersey Devils": "NJD", "New York Islanders": "NYI",
    "New York Rangers": "NYR", "Ottawa Senators": "OTT", "Philadelphia Flyers": "PHI", "Pittsburgh Penguins": "PIT",
    "San Jose Sharks": "SJS", "Seattle Kraken": "SEA", "St Louis Blues": "STL", "St. Louis Blues": "STL",
    "Tampa Bay Lightning": "TBL", "Toronto Maple Leafs": "TOR", "Utah Hockey Club": "UTA", "Utah Mammoth": "UTA",
    "Vancouver Canucks": "VAN", "Vegas Golden Knights": "VGK", "Washington Capitals": "WSH", "Winnipeg Jets": "WPG",
}


def api_key() -> str | None:
    try:
        k = st.secrets.get("ODDS_API_KEY")
    except Exception:
        k = None
    return k or os.environ.get("ODDS_API_KEY")


def _get(url: str, params: dict) -> tuple[object, dict]:
    r = requests.get(url, params=params, timeout=30)
    if r.status_code == 401:
        raise RuntimeError("The Odds API rejected the key (401). Check ODDS_API_KEY in the app's Secrets.")
    r.raise_for_status()
    return r.json(), {"remaining": r.headers.get("x-requests-remaining"), "last": r.headers.get("x-requests-last")}


@st.cache_data(ttl=30 * 60, show_spinner="Loading the NHL schedule from The Odds API…")
def events(key: str, nonce: int = 0) -> pd.DataFrame:
    """Upcoming games (free call). Columns: event_id, start (UTC string), home, away, day_ct."""
    ev, _ = _get(f"{BASE}/events", {"apiKey": key})
    e = pd.DataFrame([dict(event_id=x["id"], start=x["commence_time"], home=TEAMS.get(x["home_team"], x["home_team"]),
                           away=TEAMS.get(x["away_team"], x["away_team"])) for x in ev])
    if len(e):
        e["day_ct"] = pd.to_datetime(e.start, utc=True).dt.tz_convert("America/Chicago").dt.date
    return e


@st.cache_data(ttl=30 * 60, show_spinner="Pulling prop lines…")
def props(key: str, event_ids: tuple[str, ...], nonce: int = 0) -> tuple[pd.DataFrame, dict]:
    """Current prop lines for the given events, one row per book/market/player/line with over and under prices."""
    rows, usage = [], {}
    for eid in event_ids:
        j, usage = _get(f"{BASE}/events/{eid}/odds", {"apiKey": key, "regions": "us", "markets": ",".join(MARKETS),
                                                       "oddsFormat": "american"})
        for bk in j.get("bookmakers", []):
            for mk in bk.get("markets", []):
                for oc in mk.get("outcomes", []):
                    side = str(oc.get("name", "")).lower()
                    if side in ("over", "under") and oc.get("point") is not None:
                        rows.append(dict(event_id=eid, book=bk.get("title"), market=mk["key"],
                                         player_raw=oc.get("description", ""), line=float(oc["point"]),
                                         side=side, price=oc.get("price"), updated=mk.get("last_update")))
    d = pd.DataFrame(rows)
    if d.empty:
        return d, usage
    w = d.pivot_table(index=["event_id", "book", "market", "player_raw", "line"], columns="side", values="price",
                      aggfunc="first").reset_index()
    w["updated"] = w.merge(d.groupby(["event_id", "book", "market"]).updated.max().reset_index(),
                           on=["event_id", "book", "market"], how="left")["updated"].values
    return w.dropna(subset=["over", "under"]), usage
