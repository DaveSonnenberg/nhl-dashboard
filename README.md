# NHL Props Dashboard

Today's NHL player-prop projections against live sportsbook lines, with the betting signals that held up
in the walk-forward backtest. SOG projections for defensemen adjust for the opponent's share of shots allowed to D (a stable team trait).
Blocks projections use the opponent's shot attempts (on goal or blocked) and a rink factor: some arenas' scorekeepers
record more blocks than others (home-game vs road-game totals per team, shrunk).
Every market adjusts for home/away x back-to-back x opponent back-to-back (fit on earlier seasons): back-to-back teams,
most of all on the road, score less and defend more. Flags show 'B2B' / 'OPP B2B'.
Same model, parameters and outcome distributions as the backtest
(`data/params.json` = parameters fit on 2022-23 through 2025-26 for 2026-27).

## Deploy (one time, ~10 min)

1. **Connect Streamlit.** share.streamlit.io → *Create app* → *Deploy a public app from GitHub* → repo
   `DaveSonnenberg/nhl-dashboard`, branch `main`, main file `app.py` → Deploy.
2. **Add the keys.** App → *Settings* → *Secrets*:
   ```
   ODDS_API_KEY = "your key"
   GITHUB_TOKEN = "github_pat_..."
   ```
   The keys live only in Streamlit's Secrets, never in this repo. `GITHUB_TOKEN` is for the **History** button:
   a fine-grained token (github.com → Settings → Developer settings → Fine-grained tokens) for this repo only,
   with *Contents: Read and write*.
3. First load takes ~1–2 minutes while packages install.

Run locally: `pip install -r requirements.txt`, then `ODDS_API_KEY=... streamlit run app.py`.

## Tabs

**Props**: one market at a time (SOG, Saves, Blocks, Points, Assists, Goals) for the chosen date's games,
every player with a posted line. Columns: opponent stat for that market (last 10, rank of 32), projection (green =
below the DK line, red = above), DK and FD lines with under price, best under price at the DK line across books,
model P(under) and edge at the DraftKings line (green = BET signal, amber = Track; FD and Best U are information only), last-10 average, last-10 vs DK closing lines, and Flags.
**Lines ↻** pulls fresh lines (~6 credits a game); otherwise lines are cached 30 minutes.

Click to open:
- **Player** name: last 10 games (starts for goalies) with the DK line, over/under, and which regulars were out.
- **U-O L10 DK**: the last 10 DK closing lines, actual result and margin.
- **Opp**: the opponent's last 10 games (shots and goals for/against) and its regulars who were out.

**Flags / out**: the NHL API has no injury report, so "out" = a regular who did not dress (forwards 14:00+ TOI,
defense 17:00+, goalies with 40%+ of starts that season). Flags show each team's absences from its most recent game,
and "missed last game" for the player himself. Boxscores can't tell an injury from a healthy scratch.

**History** (popover next to Lines ↻): lists finished games whose closing lines aren't in the line history yet,
with the credit cost (~60 a game). *Pull and save* pulls their lines from 15 minutes before puck drop, grades them
with the same model, and commits the history to GitHub so it survives restarts. Click it a few times a week.

**Track record**: walk-forward results by season and cumulative units for each rule.

## Signals

| Signal | Rule | Walk-forward (DraftKings closing lines, Oct 2023 – Dec 2026, one bet per player) |
|---|---|---|
| BET under | Saves, edge ≥10% at DK | +7.8% ROI, 634 bets, t=2.1 |
| BET under | Blocks, edge ≥5% at DK | +4.5%, 4,192 bets, t=2.9 (opponent attempts + rink factor) |
| Track under | SOG, edge ≥10% at DK | +1.1%, 1,400 bets, t=0.4 (not proven) |
| (Track) | SOG, defensemen only (DK) | +6.1%, 446 bets, t=1.3 |

Saves: the backtest only graded confirmed starters. Confirm the starter before betting.
Line timing: betting early gains nothing for saves and blocks; SOG unders gained ~2 points from the
10am line, only in the last two seasons.

## Data

- `data/player_games.parquet`: NHL boxscores 2022-23 on. At run time the app adds completed games since
  (NHL API, cached 3 hours); if the NHL API can't be reached it says how old the stats are.
- `data/history.parquet`: walk-forward graded DK/FD closing main lines (Track record, last-10 vs DK).
- Model code and research pipeline: local `nhl` project folder (`src/model.py` is copied here as `model.py`).

To refresh the committed history, rerun the research pipeline and replace the files in `data/`.
