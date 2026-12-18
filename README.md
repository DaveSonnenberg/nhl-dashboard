# NHL Props Dashboard

Today's NHL player-prop projections against live sportsbook lines, with the betting signals that held up
in the walk-forward backtest. Same model, parameters and outcome distributions as the backtest
(`data/params.json` = parameters fit on 2022-23 through 2025-26 for 2026-27).

## Deploy (one time, ~10 min)

1. **Connect Streamlit.** share.streamlit.io → *Create app* → *Deploy a public app from GitHub* → repo
   `DaveSonnenberg/nhl-dashboard`, branch `main`, main file `app.py` → Deploy.
2. **Add the key.** App → *Settings* → *Secrets*:
   ```
   ODDS_API_KEY = "your key"
   ```
   The key lives only in Streamlit's Secrets, never in this repo.
3. First load takes ~1–2 minutes while packages install.

Run locally: `pip install -r requirements.txt`, then `ODDS_API_KEY=... streamlit run app.py`.

## Tabs

**Props**: every player with a posted line for the chosen date's games. Columns: projection (green = below
the DK line, red = above), DK and FD main lines with under price, best under price at the DK line across all
books, model P(under), edge (model P(under) minus the book's no-vig P(under)), signal, last-10 average,
and last-10 results vs DK closing lines. Click a row for the player's last 15 games with DK lines.
**Lines ↻** pulls fresh lines (~6 credits a game); otherwise lines are cached 30 minutes.

**Track record**: walk-forward results by season and cumulative units for each rule.

## Signals

| Signal | Rule | Walk-forward (closing lines, Oct 2023 – Dec 2026) |
|---|---|---|
| BET under | Saves, edge ≥10% at DK or FD | +9.1% ROI, 1,065 bets, t=3.2 |
| BET under | Blocks, edge ≥5% at DK | +3.6%, 3,964 bets, t=2.3 |
| Track under | SOG, edge ≥10% at DK or FD | +1.5%, 2,078 bets, t=0.7 (not proven) |

Saves: the backtest only graded confirmed starters. Confirm the starter before betting.
Line timing: betting early gains nothing for saves and blocks; SOG unders gained ~2 points from the
10am line, only in the last two seasons.

## Data

- `data/player_games.parquet`: NHL boxscores 2022-23 on. At run time the app adds completed games since
  (NHL API, cached 3 hours); if the NHL API can't be reached it says how old the stats are.
- `data/history.parquet`: walk-forward graded DK/FD closing main lines (Track record, last-10 vs DK).
- Model code and research pipeline: local `nhl` project folder (`src/model.py` is copied here as `model.py`).

To refresh the committed history, rerun the research pipeline and replace the files in `data/`.
