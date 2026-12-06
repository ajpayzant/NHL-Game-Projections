"""Hits, blocked shots and faceoffs: per-game projections for every skater, from pregame data only.

Built like the shots model: projected ice time by strength x the player's rate, then a Poisson
GLM of context terms with the history-only base as the offset. Research and every choice below:
research/hbf_*.py and research/hbf_*_out.txt (walk-forward 2023-26, leave-one-season-out).

    Hits       minutes at the league rate x his rate relative to the league (half-lives 5 / 20 / 80 /
               160 games, combined by the GLM), x the opponent's hits taken, his team's time
               without the puck, home ice (home scorers count more), PP1/PP2 (they hit less),
               size and age, playoffs (hitting jumps ~40%)
    Blocks     minutes x league rate x his relative rate (half-life 80 games), x the opponent's
               shot attempts, the share of the opponent's attempts that get blocked, his own
               team's attempts against, line slot, defensive-zone deployment, home, playoffs
    Faceoffs   draws taken: the expected draws in the game x his share, from his share of team
               draws, his share of the draws while he is on the ice (recent and last game: a
               centre moved to wing shows up there) and his per-minute rate, then rescaled so a
               team's skaters add up to the game's expected draws
               FO%: his own (heavily regressed) vs the opposing dressed takers (log5, weighted by
               their projected draws) and home ice (home centre puts his stick down last)
               wins = draws x FO%

League rates move (hits per 60 fell ~25% from 2023 to 2025), so every player rate is relative to
the league at the time, and the projection is relative rate x the league rate now.
Tested and left out: rink scorer factor (does not carry over), back-to-back, favourite /
underdog, the opposing dressed lineup instead of team averages, handedness matchups,
player-specific dispersion.

    python hbf.py [years...]      # rebuild data/lake/hbf_{year}.parquet + hbf_team_{year}.parquet
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import config as C
import ew
import fetch
import parse

ST = ("ev", "pp", "sh")
GAP = 20
HL_LEAGUE_DAYS = 30
HL_TEAM = 20
HITS_HLS = (5, 20, 80, 160)
HL_BLK, K_BLK = 80, 8.0           # events of league-average prior
HL_FO_PCT, K_FO_PCT = 160, 25.0   # draws of position-average prior
SHARE_HLS = (5, 20, 80, 160)
TAKE_HLS = (3, 10, 40)
POS_FO = {"C": 0.507, "W": 0.458, "D": 0.5}
STATS = ("hits", "blk", "fo", "fow")
LINES = {"hits": (0.5, 1.5, 2.5, 3.5, 4.5, 5.5), "blk": (0.5, 1.5, 2.5, 3.5, 4.5),
         "fo": (5.5, 9.5, 12.5, 15.5, 18.5),
         "fow": tuple(k + 0.5 for k in range(2, 15))}       # every half-point 2.5 .. 14.5
LABELS = {"hits": "Hits", "blk": "Blocked shots", "fo": "Faceoffs taken", "fow": "Faceoffs won"}


# ---------------------------------------------------------------- events from the play-by-play

def _game(year: int, gid: int):
    try:
        pbp = fetch.read_raw(year, gid, "pbp")
    except (FileNotFoundError, OSError):
        return [], [], []
    home, away = pbp["homeTeam"], pbp["awayTeam"]
    ab = {home["id"]: home["abbrev"], away["id"]: away["abbrev"]}
    other = {home["id"]: away["id"], away["id"]: home["id"]}
    team_of = {r["playerId"]: r["teamId"] for r in pbp["rosterSpots"]}
    P = defaultdict(lambda: defaultdict(int))
    T = {t: defaultdict(int) for t in ab}
    PAIRS = defaultdict(int)          # (winner, loser, strength, zone of the winner) -> draws

    def st(code, tid):
        return parse.strength(*parse._situation(code, tid == home["id"]))

    for p in pbp["plays"]:
        if p["periodDescriptor"]["periodType"] == "SO":
            break
        k = p["typeDescKey"]
        d = p.get("details") or {}
        code = p.get("situationCode", "")
        if k == "faceoff":
            w, l = d.get("winningPlayerId"), d.get("losingPlayerId")
            wt = team_of.get(w, d.get("eventOwnerTeamId"))
            if wt not in ab:
                continue
            for t in ab:
                T[t]["fo"] += 1
            T[wt]["fo_w"] += 1
            if w:
                P[w]["fo_w"] += 1
            if l:
                P[l]["fo_l"] += 1
            if w and l:
                PAIRS[(w, l, st(code, wt), d.get("zoneCode") or "")] += 1
        elif k == "hit":
            h, v = d.get("hittingPlayerId"), d.get("hitteePlayerId")
            ht = team_of.get(h, d.get("eventOwnerTeamId"))
            if ht not in ab:
                continue
            T[ht]["hits"] += 1
            T[other[ht]]["hits_tkn"] += 1
            if h:
                P[h][f"hits_{st(code, ht)}"] += 1
            if v:
                P[v]["hit_tkn"] += 1
        if k in ("shot-on-goal", "missed-shot", "blocked-shot", "goal"):
            if k == "blocked-shot" and d.get("reason") == "teammate-blocked":
                continue
            shooter = d.get("shootingPlayerId") or d.get("scoringPlayerId")
            at = team_of.get(shooter, d.get("eventOwnerTeamId"))
            if at not in ab:
                continue
            dt = other[at]
            s = st(code, dt)
            T[dt]["att_ag"] += 1
            if k == "blocked-shot":
                T[dt]["blk"] += 1
                b = d.get("blockingPlayerId")
                if b:
                    P[b][f"blk_{s}"] += 1
    prow = [{"game_id": gid, "player": q, **dict(v)} for q, v in P.items()]
    trow = [{"game_id": gid, "team": ab[t], **dict(v)} for t, v in T.items()]
    frow = [{"game_id": gid, "winner": w, "loser": l, "strength": s_, "zone": z, "n": n}
            for (w, l, s_, z), n in PAIRS.items()]
    return prow, trow, frow


P_COLS = ["fo_w", "fo_l", "hit_tkn"] + [f"{e}_{s}" for e in ("hits", "blk") for s in ST]
T_COLS = ["fo", "fo_w", "hits", "hits_tkn", "blk", "att_ag"]


def build_season(year: int) -> None:
    gids = sorted({int(f.name.split("_")[0]) for f in (C.RAW / str(year)).glob("*_pbp.json.gz")})
    pr, tr, fr = [], [], []
    for g in gids:
        a, b, f = _game(year, g)
        pr += a
        tr += b
        fr += f
    p = pd.DataFrame(pr).reindex(columns=["game_id", "player"] + P_COLS).fillna(0)
    t = pd.DataFrame(tr).reindex(columns=["game_id", "team"] + T_COLS)
    t[T_COLS] = t[T_COLS].fillna(0)
    p[P_COLS] = p[P_COLS].astype("int32")
    t[T_COLS] = t[T_COLS].astype("int32")
    p.to_parquet(C.LAKE / f"hbf_{year}.parquet", index=False)
    t.to_parquet(C.LAKE / f"hbf_team_{year}.parquet", index=False)
    f = pd.DataFrame(fr, columns=["game_id", "winner", "loser", "strength", "zone", "n"])
    f = f.astype({"winner": "int64", "loser": "int64", "n": "int16"})
    f.to_parquet(C.LAKE / f"fo_pairs_{year}.parquet", index=False)


def _load(prefix: str) -> pd.DataFrame:
    files = sorted(C.LAKE.glob(f"{prefix}_[0-9][0-9][0-9][0-9].parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


# ---------------------------------------------------------------- pregame features

def _pos3(pos: pd.Series) -> pd.Series:
    pos = pos.astype(str)
    return pd.Series(np.where(pos == "D", "D", np.where(pos == "C", "C", "W")), index=pos.index)


def _league_rates(pg: pd.DataFrame, num: list[str], den: dict[str, str]) -> pd.DataFrame:
    """Per row: the league rate num / den for the row's position (C / W / D), EW over earlier
    game-days (half-life HL_LEAGUE_DAYS days of games). Same date or later never counts."""
    hist = pg[~pg.pending]
    cols = sorted(set(num) | set(den.values()))
    daily = hist.groupby(["P3", "date"])[cols].sum().reset_index().sort_values("date")
    out = pd.DataFrame(index=pg.index)
    q = pd.DataFrame({"P3": pg.P3, "date": pg.date, "i": np.arange(len(pg))}).sort_values("date")
    parts = []
    for P, g in daily.groupby("P3"):
        g = g.copy()
        g["k"] = 0
        g["season"] = 0
        e = ew.pregame(g, "k", cols, HL_LEAGUE_DAYS)
        decay = 0.5 ** (1 / HL_LEAGUE_DAYS)
        after = (e[cols].to_numpy() + g[cols].to_numpy()) * decay   # state after this day
        parts.append(pd.DataFrame(after, columns=cols).assign(P3=P, date=g.date.to_numpy()))
    after = pd.concat(parts).sort_values("date")
    m = pd.merge_asof(q, after, on="date", by="P3", direction="backward", allow_exact_matches=False)
    m = m.set_index("i").sort_index()
    overall = hist.groupby("P3")[cols].sum()
    for c in num:
        r = m[c].to_numpy() / np.where(m[den[c]].to_numpy() > 0, m[den[c]].to_numpy(), np.nan)
        fall = (overall[c] / overall[den[c]].replace(0, np.nan)).reindex(pg.P3).to_numpy()
        out[f"lr_{c}"] = np.where(np.isfinite(r), r, fall)
    return out


def _team_states(pg: pd.DataFrame) -> pd.DataFrame:
    """Team pregame EW (half-life 20 games) per game: attempts for / against, hits taken,
    blocks, own attempts blocked, faceoffs and faceoff wins, plus the league per-game means."""
    tm = pg.drop_duplicates(["game_id", "team"])[["game_id", "team", "opp", "date", "season", "pending"]].copy()
    tt = _load("hbf_team")
    if len(tt):
        tm = tm.merge(tt, on=["game_id", "team"], how="left")
    for c in T_COLS:
        if c not in tm:
            tm[c] = np.nan
    opp = tm[["game_id", "team", "att_ag", "blk"]].rename(columns={"team": "opp", "att_ag": "att_for", "blk": "att_for_blk"})
    tm = tm.merge(opp, on=["game_id", "opp"], how="left")
    have = tm.fo.notna() & ~tm.pending
    cols = ["att_for", "att_ag", "hits_tkn", "blk", "att_for_blk", "fo", "fo_w", "gp"]
    tm["gp"] = np.where(have, 1.0, np.nan)
    for c in cols[:-1]:
        tm[c] = tm[c].where(have)
    tm = tm.sort_values(["date", "game_id", "team"]).reset_index(drop=True)
    e = ew.pregame(tm, "team", cols, HL_TEAM, 10)
    out = tm[["game_id", "team", "opp"]].copy()
    n = e.gp.where(e.gp > 0.5)
    for c in cols[:-1]:
        out[f"tpg_{c}"] = e[c] / n    # per game
    out["t_fo_pct"] = (e.fo_w + 50) / (e.fo + 100)
    # league per-game means from earlier games (EW over team-games, half-life 400)
    x = tm[["date", "season"] + cols[:-1]].copy()
    x["k"] = 0
    x["one"] = have.astype(float)
    le = ew.pregame(x, "k", cols[:-1] + ["one"], 400)
    for c in cols[:-1]:
        out[f"lg_{c}"] = le[c] / le.one.where(le.one > 0)
    for c in [k for k in out.columns if k.startswith(("tpg_", "lg_"))]:
        out[c] = out[c].fillna(out[c].median())
    return out


def add_features(pg: pd.DataFrame) -> pd.DataFrame:
    """Add the hits / blocks / faceoff pregame columns to features.build's frame (history +
    pending rows, in date order)."""
    pg = pg.copy()
    idx = pg.index
    ev = _load("hbf")
    keep = pg[["game_id", "player"]]
    if len(ev):
        m = keep.merge(ev, on=["game_id", "player"], how="left")
        for c in P_COLS:
            pg[c] = m[c].to_numpy()
    else:
        for c in P_COLS:
            pg[c] = np.nan
    done = ~pg.pending
    known_games = set(ev.game_id.unique()) if len(ev) else set()
    has_ev = done & pg.game_id.isin(known_games)
    for c in P_COLS:
        pg[c] = pg[c].fillna(0).where(has_ev)        # a game without pbp: neither events nor weight
    pg["P3"] = _pos3(pg.pos)
    pg["fo"] = pg.fo_w + pg.fo_l
    for s in ST:
        pg[f"tx_{s}"] = pg[f"toi_{s}"].where(has_ev)       # seconds, only where events exist
    pg["tx_all"] = pg[[f"tx_{s}" for s in ST]].sum(axis=1, min_count=1)
    # league rates per second by position and strength
    num = [f"{e}_{s}" for e in ("hits", "blk") for s in ST] + ["fo"]
    den = {**{f"{e}_{s}": f"tx_{s}" for e in ("hits", "blk") for s in ST}, "fo": "tx_all"}
    lr = _league_rates(pg, num, den)
    pg = pd.concat([pg, lr], axis=1)
    # expected events at the league rate in his actual minutes (history rows)
    for e in ("hits", "blk"):
        for s in ST:
            pg[f"x_{e}_{s}"] = pg[f"tx_{s}"] * pg[f"lr_{e}_{s}"]
    pg["hits_all"] = pg[[f"hits_{s}" for s in ST]].sum(axis=1, min_count=1)
    pg["x_hits_all"] = pg[[f"x_hits_{s}" for s in ST]].sum(axis=1, min_count=1)
    out = {}
    for hl in HITS_HLS:
        e = ew.pregame(pg, "player", ["hits_all", "x_hits_all"], hl, GAP)
        out[f"hb_lrel{hl}"] = np.log((e.hits_all + 1) / (e.x_hits_all + 1))
    bcols = [f"x_blk_{s}" for s in ST] + [f"blk_{s}" for s in ST]
    e = ew.pregame(pg, "player", bcols, HL_BLK, GAP)
    for s in ST:
        out[f"blk_rel_{s}"] = (e[f"blk_{s}"] + K_BLK) / (e[f"x_blk_{s}"] + K_BLK)
    # faceoffs
    tt = _load("hbf_team")
    if len(tt):
        tfo = pg[["game_id", "team"]].merge(tt[["game_id", "team", "fo"]].rename(columns={"fo": "team_fo"}),
                                            on=["game_id", "team"], how="left")
        pg["team_fo"] = tfo.team_fo.to_numpy()
    else:
        pg["team_fo"] = np.nan
    pg["team_fo"] = pg.team_fo.where(has_ev)
    pg["onfo"] = (pg.fo_oz + pg.fo_dz + pg.fo_nz).where(has_ev & pg.toi_5v5.notna())
    pg["fo_on"] = pg.fo.where(pg.onfo.notna())
    pg["tx_on"] = pg.tx_all.where(pg.onfo.notna())
    pos_share = {"C": 0.24, "W": 0.03, "D": 0.0}
    for hl in SHARE_HLS:
        e = ew.pregame(pg, "player", ["fo", "team_fo"], hl, GAP)
        pr = pg.P3.map(pos_share)
        out[f"fo_ls{hl}"] = np.log((e.fo + 20 * pr) / (e.team_fo + 20) + 1e-3)
    for hl in TAKE_HLS:
        e = ew.pregame(pg, "player", ["fo_on", "onfo"], hl, GAP)
        out[f"fo_lt{hl}"] = np.log((e.fo_on + 2 * 0.3) / (e.onfo + 2))
    prev = pg.groupby("player")[["fo_on", "onfo"]].shift(1)
    out["fo_lt_last"] = np.log((prev.fo_on + 0.3) / (prev.onfo + 1))
    e = ew.pregame(pg, "player", ["fo", "tx_all", "onfo", "tx_on", "fo_oz", "fo_dz"], 40, GAP)
    out["fo_rate"] = (e.fo + 180 * pg.lr_fo) / (e.tx_all + 180)          # per second, 3 min of prior
    out["onfo_rate"] = (e.onfo + 3600 * 0.0142) / (e.tx_on + 3600)       # on-ice draws per second
    out["dz_share"] = (e.fo_dz + 10) / (e.fo_oz + e.fo_dz + 20)
    e = ew.pregame(pg, "player", ["fo_w", "fo"], HL_FO_PCT, GAP)
    pr = pg.P3.map(POS_FO)
    out["fo_pct_own"] = (e.fo_w + K_FO_PCT * pr) / (e.fo + K_FO_PCT)
    out = pd.DataFrame(out, index=pg.index)
    out["fo_lt_last"] = out.fo_lt_last.fillna(out.fo_lt10)
    pg = pd.concat([pg, out], axis=1)
    # team context
    ts = _team_states(pg)
    own = ts.drop(columns=["opp"])
    opp = ts.drop(columns=["opp"] + [c for c in ts.columns if c.startswith("lg_")])
    opp = opp.rename(columns={c: "o" + c for c in opp.columns if c.startswith(("tpg_", "t_"))}).rename(columns={"team": "opp"})
    pg = pg.merge(own, on=["game_id", "team"], how="left").merge(opp, on=["game_id", "opp"], how="left")
    # size for the hits prior
    bio = C.LAKE / "bio.parquet"
    if bio.exists():
        b = pd.read_parquet(bio, columns=["player", "height", "weight"]).drop_duplicates("player").set_index("player")
        pg["height"] = pg.player.map(b.height)
        pg["weight"] = pg.player.map(b.weight)
    else:
        pg["height"] = pg["weight"] = np.nan
    pg.index = idx
    return pg


# ---------------------------------------------------------------- model

def _lg(x, ref):
    return np.log(np.clip(np.asarray(x, float) / np.asarray(ref, float), 0.3, 3.0))


SIZE = {"height": (73.0, 2.1), "weight": (200.0, 15.0), "age": (27.0, 4.2)}


def _dummies(s: pd.Series, levels, prefix: str) -> pd.DataFrame:
    return pd.DataFrame({f"{prefix}{k}": (s == k).astype(float) for k in levels}, index=s.index)


def _X_hits(d: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame({f"lrel{hl}": d[f"hb_lrel{hl}"] for hl in HITS_HLS}, index=d.index)
    X["opp_hits_taken"] = _lg(d.otpg_hits_tkn, d.lg_hits_tkn)
    X["own_without_puck"] = _lg(d.tpg_att_ag, d.tpg_att_for)
    X["home"] = d.is_home.astype(float)
    X = X.join(_dummies(d.given_pp.fillna(0).astype(int), (1, 2), "pp"))
    X = X.join(_dummies(d.given_line.fillna(4).astype(int).clip(1, 4), (1, 2, 3), "line"))
    for c, (m, sd) in SIZE.items():
        X[c] = ((d[c] - m) / sd).fillna(0).clip(-4, 4)
    X["playoffs"] = (d.game_type == 3).astype(float)
    X["const"] = 1.0
    return X


def _X_blk(d: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=d.index)
    X["opp_attempts"] = _lg(d.otpg_att_for, d.lg_att_for)
    X["opp_blocked_share"] = _lg(d.otpg_att_for_blk / d.otpg_att_for, d.lg_blk / d.lg_att_for)
    X["own_attempts_against"] = _lg(d.tpg_att_ag, d.lg_att_for)
    X["home"] = d.is_home.astype(float)
    X = X.join(_dummies(d.given_line.fillna(4).astype(int).clip(1, 4), (1, 2, 3), "line"))
    X["dz_share"] = d.dz_share.fillna(0.5) - 0.5
    X["playoffs"] = (d.game_type == 3).astype(float)
    X["const"] = 1.0
    return X


PO_DRAWS = 1.0   # set by fit(): playoff games have more draws (20-minute overtimes)


def _game_fo(d: pd.DataFrame, po_scale: float | None = None) -> pd.Series:
    s = PO_DRAWS if po_scale is None else po_scale
    return (d.tpg_fo + d.otpg_fo) / 2 * np.where(d.game_type == 3, s, 1.0)


def _X_fo(d: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    gfo = _game_fo(d)
    X = pd.DataFrame({f"ls{hl}": d[f"fo_ls{hl}"] for hl in SHARE_HLS}, index=d.index)
    for hl in TAKE_HLS:
        X[f"lt{hl}"] = d[f"fo_lt{hl}"]
    X["lt_last"] = d.fo_lt_last
    secs = t.toi_hat.clip(lower=1) * 60
    X["rate"] = np.log((secs * d.fo_rate / gfo).clip(1e-3, 3))
    X["on_ice"] = np.log((secs * d.onfo_rate / gfo).clip(1e-3, 3))
    X["centre"] = (d.P3 == "C").astype(float)
    # little history: the share terms lean on the position prior, which fits a regular centre
    thin = 1 / (1 + d.gp_16.fillna(0))
    X["thin"] = thin
    X["thin_centre"] = thin * X.centre
    X["thin_line"] = thin * d.given_line.fillna(4).clip(1, 4)
    X["playoffs"] = (d.game_type == 3).astype(float)
    X["const"] = 1.0
    return X.fillna(0.0)


def _bases(d: pd.DataFrame, t: pd.DataFrame) -> dict[str, pd.Series]:
    hits_off = sum(t[f"toi_{s}_hat"] * 60 * d[f"lr_hits_{s}"] for s in ST)
    blk = sum(t[f"toi_{s}_hat"] * 60 * d[f"lr_blk_{s}"] * d[f"blk_rel_{s}"] for s in ST)
    return {"hits": hits_off.clip(lower=1e-3), "blk": blk.clip(lower=1e-3), "fo": _game_fo(d).clip(lower=1)}


def _glm(y, X, offset) -> dict[str, float]:
    ok = np.isfinite(offset) & X.notna().all(axis=1).to_numpy() & np.isfinite(y)
    m = sm.GLM(y[ok], X[ok], family=sm.families.Poisson(), offset=offset[ok]).fit()
    return dict(zip(X.columns, map(float, m.params)))


def _mu(X: pd.DataFrame, base: pd.Series, b: dict) -> pd.Series:
    return base * np.exp(sum(X[k] * v for k, v in b.items()))


def _nb_alpha(y, mu) -> float:
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    return float(max(0.0, np.sum((y - mu) ** 2 - mu) / np.sum(mu ** 2)))


def _team_norm(p: pd.Series, d: pd.DataFrame, cap: tuple | None = None) -> pd.Series:
    """Scale a team's draw takers to the game's expected draws. cap = (share, k): a projected share
    of the team's draws above `share` is compressed by k (extreme shares are partly luck and don't
    fully repeat: uncapped, the busiest tenth of centres ran ~5% high), then re-scaled to add up."""
    g = [d.game_id, d.team]
    sh = p / p.groupby(g).transform("sum").where(lambda x: x > 0)
    if cap:
        c, k = cap
        sh = sh.where(sh <= c, c + (sh - c) * k)
        sh = sh / sh.groupby(g).transform("sum").where(lambda x: x > 0)
    return sh * _game_fo(d)


def _fit_cap(raw: pd.Series, d: pd.DataFrame, y: np.ndarray) -> tuple:
    """Pick the share cap that minimises centres' Poisson deviance on the training games."""
    c = (d.P3 == "C").to_numpy()

    def dev(mu):
        mu = np.clip(np.asarray(mu, float)[c], 1e-6, None); yy = y[c]
        return float(np.mean(np.where(yy > 0, yy * np.log(np.where(yy > 0, yy, 1) / mu), 0) - (yy - mu)))
    best = (dev(_team_norm(raw, d).fillna(0.0)), None)
    for share in (0.24, 0.26, 0.28, 0.30, 0.32, 0.35):
        for k in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            v = dev(_team_norm(raw, d, (share, k)).fillna(0.0))
            if v < best[0]:
                best = (v, (share, k))
    return best[1]


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _opp_takers(d: pd.DataFrame, fo_hat: pd.Series) -> pd.Series:
    """FO% of the opposing dressed takers, weighted by their projected draws."""
    tmp = pd.DataFrame({"game_id": d.game_id, "team": d.team, "w": fo_hat, "wp": fo_hat * d.fo_pct_own})
    a = tmp.groupby(["game_id", "team"])[["w", "wp"]].sum()
    a = (a.wp / a.w.where(a.w > 0)).rename("opp_p").reset_index().rename(columns={"team": "opp"})
    m = d[["game_id", "opp"]].merge(a, on=["game_id", "opp"], how="left")
    return pd.Series(m.opp_p.fillna(0.5).to_numpy(), index=d.index)


def _pct(d: pd.DataFrame, fo_hat: pd.Series, b: dict) -> pd.Series:
    z = (b["const"] + b["own"] * _logit(d.fo_pct_own) + b["opp"] * _logit(_opp_takers(d, fo_hat))
         + b["home"] * d.is_home.astype(float))
    return pd.Series(1 / (1 + np.exp(-z)), index=d.index)


def fit(d: pd.DataFrame, t: pd.DataFrame) -> dict | None:
    """d: training rows (finished, with history) from features.build; t: predict_toi for them."""
    if any(c not in d for c in ("hb_lrel5", "blk_rel_ev", "fo_ls5", "tpg_fo")):
        return None
    global PO_DRAWS
    ok = d.hits_ev.notna().to_numpy()
    d, t = d[ok], t[ok]
    tmd = d.drop_duplicates(["game_id", "team"])
    po = tmd.game_type == 3
    PO_DRAWS = float(tmd.team_fo[po].sum() / ((tmd.tpg_fo + tmd.otpg_fo)[po] / 2).sum()) if po.sum() > 50 else 1.0
    base = _bases(d, t)
    co: dict = {}
    y = {"hits": d.hits_all.to_numpy(float), "blk": d[[f"blk_{s}" for s in ST]].sum(axis=1).to_numpy(float),
         "fo": d.fo.to_numpy(float), "fow": d.fo_w.to_numpy(float)}
    Xh, Xb, Xf = _X_hits(d), _X_blk(d), _X_fo(d, t)
    co["hits"] = _glm(y["hits"], Xh, np.log(base["hits"]).to_numpy())
    co["blk"] = _glm(y["blk"], Xb, np.log(base["blk"]).to_numpy())
    co["fo"] = _glm(y["fo"], Xf, np.log(base["fo"]).to_numpy())
    mu = {"hits": _mu(Xh, base["hits"], co["hits"]), "blk": _mu(Xb, base["blk"], co["blk"])}
    raw_fo = _mu(Xf, base["fo"], co["fo"])
    co["fo_cap"] = _fit_cap(raw_fo, d, y["fo"])
    mu["fo"] = _team_norm(raw_fo, d, co["fo_cap"]).fillna(0.0)
    m = y["fo"] > 0
    Xp = np.column_stack([np.ones(m.sum()), _logit(d.fo_pct_own[m]), _logit(_opp_takers(d, mu["fo"])[m]),
                          d.is_home[m].astype(float)])
    g = sm.GLM(np.column_stack([y["fow"][m], y["fo"][m] - y["fow"][m]]), Xp, family=sm.families.Binomial()).fit()
    co["pct"] = dict(zip(("const", "own", "opp", "home"), map(float, g.params)))
    mu["fow"] = mu["fo"] * _pct(d, mu["fo"], co["pct"])
    co["alpha"] = {k: _nb_alpha(y[k], mu[k]) for k in STATS}
    co["po_draws"] = PO_DRAWS
    # Faceoffs taken / won: one negative-binomial spread misstates the lines for the busiest and
    # quietest centres (a top centre's draws vary less than a depth player's). A per-line logistic
    # recalibration of the NB chance plus the size of the projection, fitted on centres' training
    # games, fixes it (walk-forward: every faceoff line's log loss improves; FOW 14+ for the top
    # decile 20% -> 15%, actual 15%). Hits / blocks are already calibrated and are left alone.
    co["fow_cal"], co["fo_cal"] = {}, {}
    c = (d.P3 == "C").to_numpy() & (y["fo"] > 0)
    for k in ("fo", "fow"):
        m_ = np.asarray(mu[k])[c]
        for L in LINES[k]:
            pr = prob_over(m_, co["alpha"][k], L)
            yy = (y[k][c] > L).astype(float)
            if yy.sum() < 50:
                continue
            X = np.column_stack([np.ones(len(pr)), _logit(pr), np.log(np.clip(m_, 0.05, None))])
            g = sm.GLM(yy, X, family=sm.families.Binomial()).fit()
            co[f"{k}_cal"][str(L)] = [float(v) for v in g.params]
    # team totals spread more than a sum of independent players
    tm = pd.DataFrame({"game_id": d.game_id.to_numpy(), "team": d.team.to_numpy(),
                       **{f"y_{k}": y[k] for k in STATS}, **{f"m_{k}": np.asarray(mu[k]) for k in STATS}})
    tm = tm.groupby(["game_id", "team"]).sum()
    co["team_alpha"] = {k: _nb_alpha(tm[f"y_{k}"], tm[f"m_{k}"]) for k in ("hits", "blk", "fow")}
    return co


def predict(d: pd.DataFrame, t: pd.DataFrame, co: dict | None) -> pd.DataFrame:
    out = pd.DataFrame(index=d.index)
    global PO_DRAWS
    if co:
        PO_DRAWS = co.get("po_draws", 1.0)
    if not co or "tpg_fo" not in d:
        for k in STATS:
            out[f"{k}_hat"] = np.nan
        out["fo_pct_hat"] = np.nan
        return out
    base = _bases(d, t)
    out["hits_hat"] = _mu(_X_hits(d), base["hits"], co["hits"])
    out["blk_hat"] = _mu(_X_blk(d), base["blk"], co["blk"])
    cap = co.get("fo_cap")
    out["fo_hat"] = _team_norm(_mu(_X_fo(d, t), base["fo"], co["fo"]), d, tuple(cap) if cap else None).fillna(0.0)
    out["fo_pct_hat"] = _pct(d, out.fo_hat, co["pct"])
    out["fow_hat"] = out.fo_hat * out.fo_pct_hat
    return out


def multipliers(d: pd.DataFrame, t: pd.DataFrame, co: dict) -> dict[str, pd.DataFrame]:
    """Per-term multipliers behind hits / blocks (for explaining a projection)."""
    out = {}
    for k, X in (("hits", _X_hits(d)), ("blk", _X_blk(d))):
        out[k] = pd.DataFrame({c: np.exp(X[c] * v) for c, v in co[k].items()}, index=d.index)
    return out


def prob_over(mu, alpha: float, line: float) -> np.ndarray:
    """P(stat > line) for a half-point line, negative binomial (Poisson when alpha ~ 0)."""
    k = int(np.floor(line)) + 1
    mu = np.asarray(mu, float)
    if alpha < 1e-4:
        return stats.poisson.sf(k - 1, mu)
    n = 1.0 / alpha
    return stats.nbinom.sf(k - 1, n, n / (n + mu))


def probabilities(pred: pd.DataFrame, co: dict | None) -> pd.DataFrame:
    out = pd.DataFrame(index=pred.index)
    if not co:
        return out
    for k, lines in LINES.items():
        cal = co.get(f"{k}_cal", {})
        mu = pred[f"{k}_hat"].fillna(0).to_numpy(float)
        for L in lines:
            p = prob_over(mu, co["alpha"][k], L)
            if str(L) in cal:
                b = cal[str(L)]
                z = b[0] + b[1] * _logit(p) + (b[2] * np.log(np.clip(mu, 0.05, None)) if len(b) > 2 else 0.0)
                p = np.where(p > 0, 1 / (1 + np.exp(-z)), 0.0)
            out[f"p_{k}_{L}"] = p
    return out


if __name__ == "__main__":
    import sys
    years = [int(y) for y in sys.argv[1:]] or sorted(int(p.name) for p in C.RAW.iterdir() if p.is_dir())
    for y in years:
        build_season(y)
        print(y, "done", flush=True)
