"""NHL SOG and goalie-saves projections. Every feature for a game uses only earlier games."""
import numpy as np, pandas as pd

P = dict(toi_hl=3, rate_hl=40, k_rate=250, opp_hl=25, opp_alpha=1.0, own_hl=25,
         gk_hl=40, k_sv=1500, home=0.0, sv_hl=60, sa_mult=0.955, pos_alpha=0.0, pos_alpha_d=None, pos_hl=25)

def _ewm_prev(g, col, hl):
    # exponentially weighted mean of a column over each group's *previous* rows
    return g[col].transform(lambda s: s.shift(1).ewm(halflife=hl, min_periods=1).mean())

def _pit(df, num, den, by=None):
    """Point-in-time ratio sum(num)/sum(den) over rows with a strictly earlier `start` (per `by` group).
    Same-start rows never see each other. Only the very first start date in the data is back-filled."""
    keys = ([by] if by else []) + ["start"]
    a = df.groupby(keys, sort=True)[[num, den]].sum()
    c = a.groupby(level=0).cumsum().groupby(level=0).shift(1) if by else a.cumsum().shift(1)
    r = (c[num] / c[den]).rename("_r")
    r = r.groupby(level=0).bfill() if by else r.bfill()
    return df[keys].merge(r.reset_index(), on=keys, how="left")["_r"].values

def _league_mean(t, col, K=100):
    """Season-to-date league mean of `col` from strictly earlier games, shrunk toward the all-history
    point-in-time mean with K pseudo team-games. Never 0/NaN on opening night."""
    t = t.assign(_one=1.0)
    allh = _pit(t, col, "_one")
    a = t.groupby(["season", "start"], sort=True)[[col, "_one"]].sum()
    c = a.groupby(level=0).cumsum().groupby(level=0).shift(1).fillna(0).reset_index()
    m = t[["season", "start"]].merge(c, on=["season", "start"], how="left")
    return (m[col].values + K * allh) / (m["_one"].values + K)

def team_games(pg):
    t = pg.drop_duplicates(["game_id", "team"])[["game_id", "start", "season", "team", "opp", "home", "team_sog", "opp_sog"]]
    return t.sort_values("start").reset_index(drop=True)

def team_feats(pg, p=P):
    t = team_games(pg)
    g = t.groupby("team")
    t["sog_for"] = _ewm_prev(g, "team_sog", p["opp_hl"])      # shots a team generates
    t["sog_agst"] = _ewm_prev(g, "opp_sog", p["opp_hl"])      # shots a team allows
    t["lg"] = _league_mean(t, "team_sog")
    o = t[["game_id", "team", "sog_for", "sog_agst"]].rename(columns={"team": "opp", "sog_for": "opp_sog_for", "sog_agst": "opp_sog_agst"})
    return t.merge(o, on=["game_id", "opp"])

GRP = {"D": "D", "C": "C", "L": "W", "R": "W"}

def pos_share(pg, hl=25):
    """Per defending team and game: its point-in-time share of opponent SOG that went to each position group
    (D, C, W = wings), EWM over its previous games, relative to the league's point-in-time share. 1.0 = league."""
    sk = pg[(pg.pos != "G") & (pg.toi > 0)].assign(grp=lambda d: d.pos.map(GRP))
    a = sk.groupby(["game_id", "opp", "start", "grp"]).sog.sum().unstack("grp").reindex(columns=["C", "D", "W"]).fillna(0)
    a = a.reset_index().sort_values("start").reset_index(drop=True)
    a["tot"] = a[["C", "D", "W"]].sum(1)
    g = a.groupby("opp")
    ew = {c: g[c].transform(lambda s: s.shift(1).ewm(halflife=hl, min_periods=1).mean()) for c in ["C", "D", "W", "tot"]}
    out = []
    for c in ["C", "D", "W"]:
        lg = _pit(a, c, "tot")
        out.append(pd.DataFrame({"game_id": a.game_id, "opp": a.opp, "grp": c, "pos_dev": (ew[c] / ew["tot"]) / lg}))
    return pd.concat(out, ignore_index=True)

def skater_proj(pg, p=P):
    s = pg[(pg.pos != "G") & (pg.toi > 0)].sort_values("start").copy()
    g = s.groupby("player_id")
    s["n_prev"] = g.cumcount()
    s["toi_p"] = _ewm_prev(g, "toi", p["toi_hl"])
    w_sog = _ewm_prev(g, "sog", p["rate_hl"]); w_toi = _ewm_prev(g, "toi", p["rate_hl"])
    # shrink player's shots/min toward position mean with k_rate pseudo-minutes
    prior = pd.Series(_pit(s, "sog", "toi", by="pos"), index=s.index)  # point-in-time position rate
    eff_min = w_toi * np.minimum(s.n_prev, 3 * p["rate_hl"])
    s["rate"] = (w_sog * np.minimum(s.n_prev, 3 * p["rate_hl"]) + p["k_rate"] * prior) / (eff_min + p["k_rate"])
    s.loc[s.n_prev == 0, "rate"] = prior
    tf = team_feats(pg, p)[["game_id", "team", "opp_sog_agst", "lg"]]
    s = s.merge(tf, on=["game_id", "team"], how="left")
    opp = (s.opp_sog_agst / s.lg).fillna(1.0) ** p["opp_alpha"]
    s["proj"] = s.toi_p * s.rate * opp * np.where(s.home, 1 + p["home"], 1 - p["home"])
    if p.get("pos_alpha", 0) or p.get("pos_alpha_d"):   # opponent's shot mix by position (D / C / wings)
        s["grp"] = s.pos.map(GRP)
        s = s.merge(pos_share(pg, p.get("pos_hl", 25)), on=["game_id", "opp", "grp"], how="left")
        a_d = p["pos_alpha"] if p.get("pos_alpha_d") is None else p["pos_alpha_d"]   # separate exponent for D
        s["proj"] = s.proj * s.pos_dev.fillna(1.0).clip(0.5, 2.0) ** np.where(s.grp == "D", a_d, p["pos_alpha"])
    return s[s.n_prev > 0]

def goalie_proj(pg, p=P):
    tf = team_feats(pg, p)
    tf["shots_exp"] = tf.sog_agst * tf.opp_sog_for / tf.lg      # shots this team should face
    G = pg[(pg.pos == "G") & (pg.starter == True)].sort_values("start").copy()
    G["sv_rate"] = G.saves / G.shots_against.where(G.shots_against > 0)
    g = G.groupby("player_id")
    G["n_prev"] = g.cumcount()
    ws = _ewm_prev(g, "saves", p["sv_hl"]); wa = _ewm_prev(g, "shots_against", p["sv_hl"])
    G["lg_sv"] = lg_sv = _pit(G, "saves", "shots_against")  # point-in-time league save %
    n = np.minimum(G.n_prev, 3 * p["sv_hl"])
    G["svp"] = (ws * n + p["k_sv"] * lg_sv) / (wa * n + p["k_sv"])
    G.loc[G.n_prev == 0, "svp"] = G.loc[G.n_prev == 0, "lg_sv"]
    G = G.merge(tf[["game_id", "team", "shots_exp", "sog_agst"]], on=["game_id", "team"], how="left")
    G["shots_p"] = G.shots_exp.fillna(G.sog_agst) * p["sa_mult"]  # starter share + calibration, fit on 2022-24
    G["proj"] = G.shots_p * G.svp
    return G[G.n_prev > 0]

BLK_COLS = ("att", "blkd", "tblk", "tot")

def team_blocks(pg):
    """Per team-game, from boxscores: tblk = blocks by this team, blkd = this team's shots that were blocked,
    att = SOG + blkd (shot attempts that reached the net or a body; misses aren't in boxscores), tot = all blocks in the game."""
    tb = pg[pg.pos != "G"].groupby(["game_id", "team"]).blocks.sum(min_count=1).rename("tblk").reset_index()
    t = team_games(pg).merge(tb, on=["game_id", "team"], how="left")
    t = t.merge(tb.rename(columns={"team": "opp", "tblk": "blkd"}), on=["game_id", "opp"], how="left")
    t["att"] = t.team_sog + t.blkd
    t["tot"] = t.tblk + t.blkd
    return t.sort_values("start").reset_index(drop=True)

def rink_factor(pg, K=20):
    """Arena block counting, point-in-time. R = a team's home-game block totals vs its road-game totals (excess over
    league, shrunk with K pseudo-games each side). For a game: R of the home arena / ((1 + R of the player's own team) / 2),
    because the player's own rate already mixes his home and road games."""
    t = team_blocks(pg)
    lg = _league_mean(t, "tot")
    home = t.home.astype(bool)
    x = (t.tot - lg).fillna(0.0)
    played = t.tot.notna()
    def cum(mask):
        xv = x.where(mask & played, 0.0); n = (mask & played).astype(float)
        return xv.groupby(t.team).cumsum() - xv, n.groupby(t.team).cumsum() - n
    ha, hn = cum(home); aa, an = cum(~home)
    t["R"] = (lg + ha / (hn + K)) / (lg + aa / (an + K))
    v = t[home][["game_id", "R"]].rename(columns={"R": "Rv"})
    t = t.merge(v, on="game_id", how="left")
    t["rink"] = (t.Rv / ((1 + t.R) / 2)).fillna(1.0).clip(0.4, 2.5)
    return t[["game_id", "team", "rink", "R"]]

def skater_stat_proj(pg, stat, opp_col, rate_hl=40, k_rate=250, toi_hl=3, opp_hl=25, opp_alpha=1.0, rink_alpha=0.0, rink_K=20):
    """Generic: projected TOI x shrunk per-minute rate of `stat` x opponent factor.
    opp_col: per-game team-level column of what the opponent allows ('ga' goals against, 'opp_sog' shots against)."""
    s = pg[(pg.pos != "G") & (pg.toi > 0)].sort_values("start").copy()
    if stat == "assists": s["assists"] = s.points - s.goals
    g = s.groupby("player_id"); s["n_prev"] = g.cumcount()
    s["toi_p"] = _ewm_prev(g, "toi", toi_hl)
    w_y = _ewm_prev(g, stat, rate_hl); w_t = _ewm_prev(g, "toi", rate_hl)
    prior = pd.Series(_pit(s, stat, "toi", by="pos"), index=s.index)
    n = np.minimum(s.n_prev, 3 * rate_hl)
    s["rate"] = (w_y * n + k_rate * prior) / (w_t * n + k_rate)
    s.loc[s.n_prev == 0, "rate"] = prior
    t = team_games(pg).merge(pg.drop_duplicates(["game_id", "team"])[["game_id", "team", "ga"]], on=["game_id", "team"])
    if opp_col in BLK_COLS:   # boxscore shot attempts / blocks per team-game
        t = t.merge(team_blocks(pg)[["game_id", "team", opp_col]], on=["game_id", "team"], how="left")
    elif opp_col not in t:   # any other per-team-game column carried on the player rows (e.g. from play-by-play)
        t = t.merge(pg.drop_duplicates(["game_id", "team"])[["game_id", "team", opp_col]], on=["game_id", "team"], how="left")
    tg = t.groupby("team"); t["allow"] = _ewm_prev(tg, opp_col, opp_hl)
    t["lg"] = _league_mean(t, opp_col)
    o = t[["game_id", "team", "allow", "lg"]].rename(columns={"team": "opp"})
    s = s.merge(o, on=["game_id", "opp"], how="left")
    s["proj"] = s.toi_p * s.rate * ((s.allow / s.lg).fillna(1.0) ** opp_alpha)
    if rink_alpha:   # arena scorekeeping (blocks)
        s = s.merge(rink_factor(pg, rink_K)[["game_id", "team", "rink"]], on=["game_id", "team"], how="left")
        s["proj"] = s.proj * s.rink.fillna(1.0) ** rink_alpha
    return s[s.n_prev > 0]
