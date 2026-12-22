"""Player-game history: the committed parquet plus any completed games since, pulled from the NHL API.

The committed file (data/player_games.parquet) is the source of truth for backtests. At run time the app
adds completed games played after it (cached 3 hours) so projections use the latest results. If the NHL
API can't be reached, the app keeps working on the committed history and says how old it is.
"""
from __future__ import annotations

import concurrent.futures as cf
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

DATA = Path(__file__).parent / "data"
NHL = "https://api-web.nhle.com/v1"
DONE = {"OFF", "FINAL"}


def _get(url: str, tries: int = 5) -> dict:
    """GET with backoff: the NHL API answers 429 when hit too fast."""
    for k in range(tries):
        try:
            r = requests.get(url, timeout=20)
        except requests.RequestException:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))
            continue
        if r.status_code in (429, 500, 502, 503, 504) and k < tries - 1:
            time.sleep(float(r.headers.get("Retry-After") or 3 * (k + 1)))
            continue
        r.raise_for_status()
        return r.json()


def schedule_range(d0: date, d1: date) -> pd.DataFrame:
    """NHL schedule rows from d0 to d1 (the endpoint returns a week per call)."""
    rows, d = [], d0
    while d <= d1:
        j = _get(f"{NHL}/schedule/{d.isoformat()}")
        for day in j.get("gameWeek", []):
            for g in day.get("games", []):
                rows.append(dict(game_id=g["id"], season=g.get("season"), game_type=g.get("gameType"),
                                 start=g.get("startTimeUTC"), state=g.get("gameState"),
                                 home=g["homeTeam"]["abbrev"], away=g["awayTeam"]["abbrev"],
                                 home_score=g["homeTeam"].get("score"), away_score=g["awayTeam"].get("score")))
        d += timedelta(days=7)
    s = pd.DataFrame(rows)
    return s.drop_duplicates("game_id") if len(s) else s


def parse_box(b: dict, srow: dict) -> list[dict]:
    """One boxscore -> player rows, same columns as data/player_games.parquet (see build.py in the model folder)."""
    rows = []
    for side, opp in (("homeTeam", "awayTeam"), ("awayTeam", "homeTeam")):
        for grp in ("forwards", "defense", "goalies"):
            for p in b["playerByGameStats"][side][grp]:
                m, s = p["toi"].split(":")
                rows.append(dict(game_id=srow["game_id"], team=b[side]["abbrev"], opp=b[opp]["abbrev"], home=side == "homeTeam",
                                 player_id=p["playerId"], name=p["name"]["default"], pos=p["position"],
                                 toi=int(m) + int(s) / 60, sog=p.get("sog"), goals=p.get("goals"), points=p.get("points"),
                                 blocks=p.get("blockedShots"), starter=p.get("starter"), shots_against=p.get("shotsAgainst"),
                                 saves=p.get("saves"), goals_against=p.get("goalsAgainst"),
                                 team_sog=b[side].get("sog"), opp_sog=b[opp].get("sog"),
                                 season=srow["season"], game_type=srow["game_type"], start=srow["start"],
                                 home_score=b["homeTeam"].get("score"), away_score=b["awayTeam"].get("score")))
    return rows


def _fetch_new(pg: pd.DataFrame) -> pd.DataFrame:
    last = pd.Timestamp(pg.start.max()).date()
    today = datetime.now(timezone.utc).date()
    s = schedule_range(last - timedelta(days=1), today)
    if s.empty:
        return pg.iloc[:0]
    todo = s[s.state.isin(DONE) & s.game_type.isin([2, 3]) & ~s.game_id.isin(pg.game_id)]
    rows = []
    with cf.ThreadPoolExecutor(3) as ex:
        for srow, b in zip(todo.to_dict("records"),
                           ex.map(lambda g: _get(f"{NHL}/gamecenter/{g}/boxscore"), todo.game_id)):
            rows += parse_box(b, srow)
    new = pd.DataFrame(rows)
    if new.empty:
        return new
    new["ga"] = new.away_score.where(new.home, new.home_score)
    return new


@st.cache_data(ttl=3 * 3600, show_spinner="Adding the latest games from the NHL API…")
def player_games() -> tuple[pd.DataFrame, str]:
    pg = pd.read_parquet(DATA / "player_games.parquet")
    try:
        new = _fetch_new(pg)
        if len(new):
            pg = pd.concat([pg, new[pg.columns]], ignore_index=True)
        status = f"Stats through {pd.Timestamp(pg.start.max()).tz_convert('America/Chicago'):%b %d} games" + \
                 (f" ({new.game_id.nunique()} added from the NHL API)" if len(new) else "")
    except Exception as e:  # keep working on the committed history
        status = (f"NHL API update failed ({type(e).__name__}); stats only through "
                  f"{pd.Timestamp(pg.start.max()).tz_convert('America/Chicago'):%b %d} games")
    return pg, status


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def names() -> pd.DataFrame:
    return pd.read_parquet(DATA / "names.parquet")


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def history() -> pd.DataFrame:
    """Walk-forward graded closing lines (T-15), DraftKings + FanDuel main lines, Oct 2023 on."""
    return pd.read_parquet(DATA / "history.parquet")


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def nhl_game_ids(d0: date, d1: date) -> pd.DataFrame:
    """NHL game ids for upcoming games (empty if the NHL API can't be reached)."""
    try:
        s = schedule_range(d0, d1)
        return s[["game_id", "home", "away", "start", "season", "game_type"]] if len(s) else s
    except Exception:
        return pd.DataFrame(columns=["game_id", "home", "away", "start", "season", "game_type"])


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def player_pos() -> pd.Series:
    """player_id -> most recent position."""
    pg = pd.read_parquet(DATA / "player_games.parquet", columns=["player_id", "pos", "start"])
    return pg.sort_values("start").drop_duplicates("player_id", keep="last").set_index("player_id").pos
