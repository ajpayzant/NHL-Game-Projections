"""Round 5: more data for hits / blocks / faceoffs. python -m research.hbf_round5 -> research/hbf_round5_out.txt

  A. opposing DRESSED lineup instead of team averages: their hits-taken rate and shot-attempt rate x projected TOI
  B. zone deployment: player's EW defensive-zone share of on-ice faceoffs (lake fo_oz/fo_dz)
  C. bio prior (height, weight, age) for low-sample players
  D. faceoffs taken = on-ice draws x share taken while on ice; last-game share (role changes)
  E. draw-level: handedness x dot side, zone-specific FO% (built from raw pbp)
  F. player-specific dispersion; team totals blended with team history
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

import ew
import fetch
import parse
from research import hbf_eval as E
from research.hbf_common import H
import research.hbf_round2 as R2

d, y, XC, rel_base, lg = R2.d, R2.y, R2.XC, R2.rel_base, R2.lg
out = open("research/hbf_round5_out.txt", "w", encoding="utf-8")


def say(*a):
    print(*a, file=out, flush=True)
    print(*a, flush=True)


YRS = list(range(2018, 2027))
# ---------------------------------------------------------------- extra per skater-game history
sg = parse.load("skater_games", YRS)[["game_id", "player", "date", "season", "fo_oz", "fo_dz", "fo_nz", "toi"]]
sg["date"] = sg.date.astype(str)
att = []
for yr in YRS:
    s = parse.load("shots", [yr])[["game_id", "shooter", "event"]]
    a = s.groupby(["game_id", "shooter"]).size().rename("att").reset_index().rename(columns={"shooter": "player"})
    att.append(a)
att = pd.concat(att)
att["player"] = att.player.astype("int64")
hb = pd.concat([pd.read_parquet(H / f"hbf_{yr}.parquet", columns=["game_id", "player", "hit_tkn"]) for yr in YRS])
sg = sg.merge(att, on=["game_id", "player"], how="left").merge(hb, on=["game_id", "player"], how="left")
sg[["att", "hit_tkn"]] = sg[["att", "hit_tkn"]].fillna(0)
sg["onfo"] = sg.fo_oz + sg.fo_dz + sg.fo_nz
sg["toi"] = sg.toi.fillna(0)
sg = sg.sort_values(["date", "game_id", "player"]).reset_index(drop=True)
e = ew.pregame(sg, "player", ["fo_oz", "fo_dz", "onfo", "att", "hit_tkn", "toi"], 40, 20)
sg["dz_share"] = ((e.fo_dz + 10 * 0.5) / (e.fo_oz + e.fo_dz + 20)).to_numpy()
sg["onfo_rate"] = ((e.onfo + 60 * 0.85 / 60) / (e.toi / 60 + 60)).to_numpy()    # on-ice draws per minute
sg["att_rate"] = ((e.att + 60 * 0.18) / (e.toi / 60 + 60)).to_numpy()           # attempts per minute
sg["hit_tkn_rate"] = ((e.hit_tkn + 60 * 0.07) / (e.toi / 60 + 60)).to_numpy()   # hits taken per minute
d = d.merge(pd.read_parquet("data/backtest/backtest_last.parquet", columns=["game_id", "player", "line", "pp_unit"]), on=["game_id", "player"], how="left")
d = d.merge(sg[["game_id", "player", "dz_share", "onfo_rate", "att_rate", "hit_tkn_rate", "onfo"]], on=["game_id", "player"], how="left")
reg = (d.game_type == 2).to_numpy()

# A. opposing dressed lineup: sum over opposing skaters of rate x their projected minutes
d["exp_att"] = d.att_rate * d.toi_hat
d["exp_htk"] = d.hit_tkn_rate * d.toi_hat
tsum = d.groupby(["game_id", "team"])[["exp_att", "exp_htk"]].sum().reset_index().rename(columns={"team": "opp", "exp_att": "opp_lineup_att", "exp_htk": "opp_lineup_htk"})
d = d.merge(tsum, on=["game_id", "opp"], how="left")
ref_att, ref_htk = d.opp_lineup_att[reg].mean(), d.opp_lineup_htk[reg].mean()

bio = pd.read_parquet("data/lake/bio.parquet")
d = d.merge(bio[["player", "height", "weight", "birth"]], on="player", how="left")
d["age"] = (pd.to_datetime(d.date) - pd.to_datetime(d.birth)).dt.days / 365.25
low = (d.gp_prev < 82).astype(float)

for ev, hl, K in (("hits", 20, 1), ("blk", 80, 8)):
    b = rel_base(ev, hl, K)
    X0 = XC[ev].drop(columns="rink")
    if ev == "blk":
        X0 = X0.assign(**pd.get_dummies(d.line.fillna(0).astype(int).astype(str), prefix="ln", drop_first=True).astype(float))
    else:
        X0 = X0.assign(**pd.get_dummies(d.pp_unit.fillna(0).astype(int).astype(str), prefix="pp", drop_first=True).astype(float)) if "pp_unit" in d else X0
    p0, _ = E.glm_loso(d, y[ev], b, X0)
    d0 = E.dev(y[ev][reg], p0[reg])
    say(f"\n{ev.upper()} current best dev {d0:.5f}")
    tests = {}
    if ev == "hits":
        tests["A opp dressed hits-taken"] = pd.DataFrame({"opp_line_htk": lg(d.opp_lineup_htk, ref_htk).fillna(0)})
        tests["A opp dressed (replace team avg)"] = None
    else:
        tests["A opp dressed attempts"] = pd.DataFrame({"opp_line_att": lg(d.opp_lineup_att, ref_att).fillna(0)})
        tests["A opp dressed (replace team avg)"] = None
    tests["B dz share"] = pd.DataFrame({"dz": (d.dz_share.fillna(0.5) - 0.5)})
    zh = lambda c: ((d[c] - d[c][reg].mean()) / d[c][reg].std()).fillna(0)
    tests["C bio x low sample"] = pd.DataFrame({"h_low": zh("height") * low, "w_low": zh("weight") * low, "age_low": zh("age") * low})
    tests["C bio all players"] = pd.DataFrame({"h": zh("height"), "w": zh("weight"), "age": zh("age")})
    for nm, X in tests.items():
        if X is None:
            Xr = X0.drop(columns=["opp_hits_tkn"] if ev == "hits" else ["opp_att"]).copy()
            Xr["opp_line"] = lg(d.opp_lineup_htk, ref_htk).fillna(0) if ev == "hits" else lg(d.opp_lineup_att, ref_att).fillna(0)
        else:
            Xr = pd.concat([X0, X], axis=1)
        p, co = E.glm_loso(d, y[ev], b, Xr)
        ks = [c for c in Xr.columns if c not in X0.columns]
        dv = E.dev(y[ev][reg], p[reg])
        say(f"  {nm:34s} {dv:.5f} ({(dv / d0 - 1) * 100:+.3f}%)  " + str({s: [co[s][k] for k in ks] for s in E.TEST}))
        lowm = reg & (low == 1).to_numpy()
        if nm.startswith("C"):
            say(f"      low-sample players: dev {E.dev(y[ev][lowm], p0[lowm]):.4f} -> {E.dev(y[ev][lowm], p[lowm]):.4f}; pred/act {p0[lowm].sum() / y[ev][lowm].sum():.3f} -> {p[lowm].sum() / y[ev][lowm].sum():.3f}")
    # F. player-specific dispersion persistence
    rr = pd.DataFrame({"pl": d.player, "s": d.season, "y": y[ev], "p": p0})[reg]
    rr["z"] = (rr.y - rr.p) ** 2 / rr.p
    g = rr.groupby(["pl", "s"]).agg(z=("z", "mean"), n=("z", "size"))
    g = g[g.n >= 40].z.unstack()
    say(f"  F dispersion: player-season mean Pearson chi2 sd {g.stack().std():.3f}; corr next season {[round(g[s].corr(g[s + 1]), 3) for s in (2023, 2024)]}")
    d[f"best_{ev}"] = p0

# ---------------------------------------------------------------- D. faceoffs taken decomposition
say("\nFACEOFFS TAKEN")
p3 = pd.read_parquet(H / "preds3.parquet")
d = d.merge(p3, on=["game_id", "player"], how="left")
yf = d.fo.to_numpy(float)
cm = (d.P == "C").to_numpy()
regc = reg & cm
say(f"  current (blend, team-normalised) dev all {E.dev(yf[reg], d.pf3[reg]):.5f} C {E.dev(yf[regc], d.pf3[regc]):.5f}")
# share of on-ice draws taken, EW
d = d.sort_values(["date", "game_id", "player"]).reset_index(drop=True)
reg = (d.game_type == 2).to_numpy(); cm = (d.P == "C").to_numpy(); regc = reg & cm; yf = d.fo.to_numpy(float)
full = sg.merge(pd.concat([pd.read_parquet(H / f"hbf_{yr}.parquet", columns=["game_id", "player", "fo_w", "fo_l"]) for yr in YRS]), on=["game_id", "player"], how="left").fillna({"fo_w": 0, "fo_l": 0})
full["fo"] = full.fo_w + full.fo_l
full = full.sort_values(["date", "game_id", "player"]).reset_index(drop=True)
for hl in (3, 10, 40):
    e = ew.pregame(full, "player", ["fo", "onfo"], hl, 20)
    full[f"tk{hl}"] = ((e.fo + 2 * 0.3) / (e.onfo + 2)).to_numpy()
last = full.groupby("player")[["fo", "onfo"]].shift(1)
full["tk_last"] = ((last.fo + 0.3) / (last.onfo + 1)).to_numpy()
d = d.merge(full[["game_id", "player", "tk3", "tk10", "tk40", "tk_last"]], on=["game_id", "player"], how="left")
gfo = (((d.t_fo / d.t_gp1.replace(0, np.nan)).fillna(d.lg_fo) + (d.o_fo / d.o_gp1.replace(0, np.nan)).fillna(d.lg_fo)) / 2)
onice = d.onfo_rate * d.toi_hat  # expected on-ice draws
X = pd.DataFrame({"lpf3": np.log(d.pf3.clip(0.01)), "ltk3": np.log(d.tk3), "ltk10": np.log(d.tk10), "ltk40": np.log(d.tk40),
                  "ltk_last": np.log(d.tk_last.fillna(d.tk10)), "lon": np.log(onice.clip(0.1))})
X = X.fillna(X.median())
pD, coD = E.glm_loso(d, yf, np.ones(len(d)), X)
tot = pd.Series(pD).groupby([d.game_id, d.team]).transform("sum").to_numpy()
pDn = pD / tot * gfo.to_numpy()
say(f"  + on-ice draws x share taken (GLM with current as feature): dev all {E.dev(yf[reg], pD[reg]):.5f} C {E.dev(yf[regc], pD[regc]):.5f}; normalised C {E.dev(yf[regc], pDn[regc]):.5f}")
say(f"    coefs {coD[2025]}")
for nm, p in (("current", d.pf3.to_numpy()), ("decomposed", pDn)):
    q = pd.qcut(p[regc], 10, labels=False, duplicates="drop")
    r = pd.DataFrame({"q": q, "y": yf[regc], "p": p[regc]}).groupby("q").sum()
    say(f"    {nm} C deciles: " + " ".join(f"{v:.2f}" for v in (r.p / r.y)))
# where the remaining draw error comes from: players whose share changed (C moved to wing / back)
chg = regc & (np.abs(np.log(d.tk_last.fillna(d.tk10) / d.tk10)) > 0.5).to_numpy()
say(f"  rows where last-game share differs >65% from usual: {chg.mean() / regc.mean():.1%} of C rows; dev there {E.dev(yf[chg], d.pf3.to_numpy()[chg]):.3f} vs elsewhere {E.dev(yf[regc & ~chg], d.pf3.to_numpy()[regc & ~chg]):.3f}")

# ---------------------------------------------------------------- E. draw-level: handedness, dot side, zone
say("\nDRAW LEVEL (faceoff win prob)")
hand = dict(zip(bio.player, bio.shoots))
rows = []
for yr in (2023, 2024, 2025):
    for f in sorted((fetch.C.RAW / str(yr)).glob("*_pbp.json.gz")):
        gid = int(f.name.split("_")[0])
        pbp = fetch.read_raw(yr, gid, "pbp")
        if pbp.get("gameType") != 2:
            continue
        home = pbp["homeTeam"]["id"]
        team_of = {r["playerId"]: r["teamId"] for r in pbp["rosterSpots"]}
        for p in pbp["plays"]:
            if p["typeDescKey"] != "faceoff":
                continue
            dd = p.get("details") or {}
            w, l = dd.get("winningPlayerId"), dd.get("losingPlayerId")
            if not w or not l:
                continue
            x, yy, side = dd.get("xCoord"), dd.get("yCoord"), p.get("homeTeamDefendingSide")
            # assign to the home taker's perspective
            hp, ap = (w, l) if team_of.get(w) == home else (l, w)
            rows.append((gid, hp, ap, int(hp == w), dd.get("zoneCode"), x, yy, side, team_of.get(w) == dd.get("eventOwnerTeamId")))
dr = pd.DataFrame(rows, columns=["game_id", "hp", "ap", "hwin", "zone_owner", "x", "y", "side", "chk"])
# home taker's attacking direction: defends left -> attacks +x; facing +x, his left is +y
facing = np.where(dr.side == "left", 1, np.where(dr.side == "right", -1, 0))
dr["dot_left"] = np.where((dr.y.abs() > 5) & (facing != 0), np.sign(dr.y * facing) > 0, np.nan)   # dot on home taker's left
dr["hh"] = dr.hp.map(hand); dr["ah"] = dr.ap.map(hand)
# pregame FO% of both takers
pc = d[["game_id", "player", "p160_fo_w", "p160_fo", "P"]].copy()
pc["pct"] = (pc.p160_fo_w + 25 * pc.P.map({"C": 0.507, "W": 0.458, "D": 0.5})) / (pc.p160_fo + 25)
dr = dr.merge(pc[["game_id", "player", "pct"]].rename(columns={"player": "hp", "pct": "hpct"}), on=["game_id", "hp"]).merge(
    pc[["game_id", "player", "pct"]].rename(columns={"player": "ap", "pct": "apct"}), on=["game_id", "ap"])
dr["season"] = dr.game_id // 1000000
lo = lambda p: np.log(p / (1 - p))
dr["base"] = lo(dr.hpct) - lo(dr.apct)
dr = dr.dropna(subset=["hh", "ah"])
same = (dr.hh == dr.ah).astype(float)
# strong side: dot on a left-shot's forehand... encode home taker hand x dot side
hl_ = (dr.hh == "L").astype(float); al_ = (dr.ah == "L").astype(float)
dl = dr.dot_left
Xd = pd.DataFrame({"const": 1.0, "base": dr.base,
                   "h_L_dotleft": np.where(dl.notna(), hl_ * (dl == 1) - hl_ * (dl == 0), 0),   # home L-shot on his left dot vs right
                   "a_L_dotleft": np.where(dl.notna(), al_ * (dl == 1) - al_ * (dl == 0), 0),
                   "h_R_dotleft": np.where(dl.notna(), (1 - hl_) * (dl == 1) - (1 - hl_) * (dl == 0), 0),
                   "a_R_dotleft": np.where(dl.notna(), (1 - al_) * (dl == 1) - (1 - al_) * (dl == 0), 0),
                   "dotleft": np.where(dl.notna(), (dl == 1).astype(float) - (dl == 0), 0)})
say(f"  {len(dr):,} draws 2023-26 regular season; home taker win rate {dr.hwin.mean():.4f}")
for cols in (["const", "base"], ["const", "base", "dotleft", "h_L_dotleft", "a_L_dotleft"]):
    lls = []
    for s in (2023, 2024, 2025):
        tr, te = (dr.season != s).to_numpy(), (dr.season == s).to_numpy()
        m = sm.GLM(dr.hwin[tr], Xd.loc[tr, cols], family=sm.families.Binomial()).fit()
        p = m.predict(Xd.loc[te, cols])
        lls.append(-np.mean(dr.hwin[te] * np.log(p) + (1 - dr.hwin[te]) * np.log(1 - p)))
    say(f"  {'+'.join(cols):50s} held-out ll {np.mean(lls):.5f}  coefs(all) {sm.GLM(dr.hwin, Xd[cols], family=sm.families.Binomial()).fit().params.round(3).to_dict()}")
# pregame-usable: same-hand vs opposite-hand matchup (dot side unknown pregame)
Xs = pd.DataFrame({"const": 1.0, "base": dr.base, "same_hand": same, "hL": hl_, "aL": al_})
m = sm.GLM(dr.hwin, Xs, family=sm.families.Binomial()).fit()
say(f"  pregame hand terms: {m.params.round(3).to_dict()}  (p same_hand {m.pvalues['same_hand']:.3f})")
out.close()
