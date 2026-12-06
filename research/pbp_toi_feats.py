"""Candidate pregame deployment / ice-time features for research/pbp_toi_eval.py:
python -m research.pbp_toi_feats -> research/_cache/pbp/toi_feats.parquet (game_id, player, ...)

All are built from earlier games only (ew.pregame shifts by one game).
    ev_share_h{6,8,10}    the EV share EW at longer short-memory half-lives (live: 4)
    ev_share_4w{0,25,50}  the 4-game EV share with an abnormal game down-weighted to w (0, .25, .5);
    ev_share_4x{0,25}     the same with only early exits / low 3rd periods counted as abnormal
                          abnormal = he left early (last shift > 10 min before the end of
                          regulation, or 3rd-period time < 40% of his average 1st/2nd period),
                          or a blowout (final margin 4+)
    slot_usual            EW-16 of his slot value (the team share of the slot he played): lets
                          tonight's slot split into his usual level and the change from it
    sh_n_rel, sh_len_rel, long_rel   EW-10 shifts per game / mean shift length / long-shift share,
                          relative to the F or D league average that season-to-date (pregame)
    team_vol              EW-10 share of a team's skaters whose line changed from the team's
                          previous game (coach line-juggling)
    streak                games in a row (before tonight) his given linemates were his actual
                          linemates (F: both, D: the partner)
"""
from pathlib import Path

import numpy as np
import pandas as pd

import ew
import features as F

CACHE = Path(__file__).parent / "_cache"
f = pd.read_parquet(CACHE / "ft_last.parquet", columns=[
    "game_id", "date", "season", "game_type", "team", "player", "grp", "toi", "toi_ev", "pool_ev", "slot_ev", "aslot_ev",
    "line", "lm_f1", "lm_f2", "lm_d1", "given_m1", "given_m2", "given_d1", "pending"])
f = f.sort_values(["date", "game_id"]).reset_index(drop=True)
sh = pd.concat([pd.read_parquet(p) for p in sorted((CACHE / "pbp").glob("shifts_*.parquet"))], ignore_index=True)
tg = pd.read_parquet("data/lake/team_games.parquet", columns=["game_id", "team", "goals", "goals_against", "last_period_type"])
tg["team"] = tg.team.astype(str)
f["team"] = f.team.astype(str)
d = f.merge(sh.drop(columns="team"), on=["game_id", "player"], how="left").merge(tg, on=["game_id", "team"], how="left")
assert len(d) == len(f)
out = pd.DataFrame({"game_id": d.game_id, "player": d.player})

# ---- abnormal games
early_exit = d.last_shift_t.notna() & (d.last_shift_t < 3600 - 600)
p12 = (d.toi_p1 + d.toi_p2) / 2
p3_low = d.toi_p3.notna() & (p12 > 120) & (d.toi_p3 < 0.4 * p12)
blowout = (d.goals - d.goals_against).abs() >= 4
abn = (early_exit | p3_low | blowout).to_numpy()
print(f"abnormal games: {abn.mean():.1%} (early exit {early_exit.mean():.1%}, low 3rd {p3_low.mean():.1%}, blowout {blowout.mean():.1%})")

for hl in (6, 8, 10):
    e = ew.pregame(d, "player", ["toi_ev", "pool_ev"], hl, F.SHARE_GAP)
    out[f"ev_share_h{hl}"] = (e.toi_ev / e.pool_ev.where(e.pool_ev > 0)).to_numpy()
exit_only = (early_exit | p3_low).to_numpy()
for w, flag, tag in ((0.0, abn, "w0"), (0.25, abn, "w25"), (0.5, abn, "w50"), (0.25, exit_only, "x25"), (0.0, exit_only, "x0")):
    wt = np.where(flag, w, 1.0)
    tmp = pd.DataFrame({"player": d.player, "season": d.season, "date": d.date, "a": d.toi_ev * wt, "b": d.pool_ev * wt})
    e = ew.pregame(tmp, "player", ["a", "b"], 4, F.SHARE_GAP)
    out[f"ev_share_4{tag}"] = (e.a / e.b.where(e.b > 0)).to_numpy()

# refinements: weight level, separate weights, the 16-game and PP / PK shares, last game's flag
exit_arr = (early_exit | p3_low).to_numpy()
blow_arr = blowout.to_numpy()
for tag, wt in (("4w10", np.where(abn, 0.1, 1.0)), ("4m", np.where(exit_arr, 0.0, np.where(blow_arr, 0.5, 1.0))),
                ("4m2", np.where(exit_arr, 0.1, np.where(blow_arr, 0.33, 1.0)))):
    tmp = pd.DataFrame({"player": d.player, "season": d.season, "date": d.date, "a": d.toi_ev * wt, "b": d.pool_ev * wt})
    e = ew.pregame(tmp, "player", ["a", "b"], 4, F.SHARE_GAP)
    out[f"ev_share_{tag}"] = (e.a / e.b.where(e.b > 0)).to_numpy()
wt = np.where(abn, 0.25, 1.0)
ft2 = pd.read_parquet(CACHE / "ft_last.parquet", columns=["game_id", "player", "toi_pp", "pp_secs", "toi_sh", "sh_secs"])
d = d.merge(ft2, on=["game_id", "player"], how="left")
for hl in (4, 16):
    tmp = pd.DataFrame({"player": d.player, "season": d.season, "date": d.date, "a": d.toi_ev * wt, "b": d.pool_ev * wt,
                        "pa": d.toi_pp * wt, "pb": d.pp_secs * wt, "sa": d.toi_sh * wt, "sb": d.sh_secs * wt})
    e = ew.pregame(tmp, "player", ["a", "b", "pa", "pb", "sa", "sb"], hl, F.SHARE_GAP)
    if hl == 16:
        out["ev_share_16w25"] = (e.a / e.b.where(e.b > 0)).to_numpy()
    out[f"pp_share_{hl}w25"] = (e.pa / e.pb.where(e.pb > 0)).to_numpy()
    out[f"sh_share_{hl}w25"] = (e.sa / e.sb.where(e.sb > 0)).to_numpy()
prev = pd.DataFrame({"player": d.player, "abn": abn.astype(float), "ex": exit_arr.astype(float)}).groupby("player")[["abn", "ex"]].shift(1)
out["prev_abn"], out["prev_exit"] = prev.abn.fillna(0).to_numpy(), prev.ex.fillna(0).to_numpy()

# ---- usual slot
e = ew.pregame(d.assign(one=1.0, v=d.aslot_ev), "player", ["v", "one"], 16, F.SHARE_GAP)
out["slot_usual"] = (e.v / e.one.where(e.one > 0)).to_numpy()

# ---- shift profile, relative to the F / D league average from earlier days
for col, name in (("shifts", "sh_n_rel"), ("shift_mean", "sh_len_rel"), ("long_share", "long_rel")):
    e = ew.pregame(d.assign(one=d[col].notna().astype(float), v=d[col]), "player", ["v", "one"], 10, F.SHARE_GAP)
    mine = e.v / e.one.where(e.one > 0)
    lg = d.groupby(["grp", "date"])[col].mean().groupby(level=0).transform(lambda s: s.expanding().mean().shift(1))
    lgv = pd.Series(list(zip(d.grp, d.date))).map(lg.to_dict()).to_numpy()
    out[name] = (mine / lgv).to_numpy()

# ---- coach line-juggling: share of a team's skaters whose line differs from the team's previous game
t = d[["game_id", "date", "team", "player", "line"]].dropna(subset=["line"]).copy()
t = t.sort_values(["date", "game_id"])
prev_gid = t.drop_duplicates(["team", "game_id"]).assign(prev=lambda x: x.groupby("team").game_id.shift(1))[["team", "game_id", "prev"]]
t = t.merge(prev_gid, on=["team", "game_id"])
last_line = t[["game_id", "player", "line"]].rename(columns={"game_id": "prev", "line": "prev_line"})
t = t.merge(last_line, on=["prev", "player"], how="left")
chg = t.assign(c=(t.line != t.prev_line) & t.prev_line.notna(), k=t.prev_line.notna()).groupby(["team", "game_id"], sort=False).agg(
    c=("c", "sum"), k=("k", "sum"), date=("date", "first")).reset_index()
chg["v"] = chg.c / chg.k.where(chg.k > 0)
chg["one"] = chg.v.notna().astype(float)
chg = chg.sort_values(["date", "game_id"]).reset_index(drop=True)
chg["season"] = chg.game_id // 1_000_000
e = ew.pregame(chg, "team", ["v", "one"], 10, 5)
chg["team_vol"] = e.v / e.one.where(e.one > 0)
vol = d[["game_id", "team"]].merge(chg[["game_id", "team", "team_vol"]], on=["game_id", "team"], how="left")
out["team_vol"] = vol.team_vol.to_numpy()

# ---- line stability: consecutive earlier games his given mates were his actual mates
mates = {}
streak = np.zeros(len(d))
gm1, gm2, gd1 = d.given_m1.to_numpy(), d.given_m2.to_numpy(), d.given_d1.to_numpy()
l1, l2, ld = d.lm_f1.to_numpy(), d.lm_f2.to_numpy(), d.lm_d1.to_numpy()
isF = (d.grp == "F").to_numpy()
hist = {}   # player -> list of (mate set) in game order
for i, p in enumerate(d.player.to_numpy()):
    want = frozenset(x for x in ((gm1[i], gm2[i]) if isF[i] else (gd1[i],)) if x == x and x is not None)
    h = hist.get(p, [])
    n = 0
    if want:
        for s in reversed(h):
            if want <= s:
                n += 1
            else:
                break
    streak[i] = n
    got = frozenset(x for x in ((l1[i], l2[i]) if isF[i] else (ld[i],)) if x == x and x is not None)
    hist.setdefault(p, []).append(got)
out["streak"] = streak
out.to_parquet(CACHE / "pbp" / "toi_feats.parquet", index=False)
print(out.describe().T[["count", "mean", "50%"]].round(3))
