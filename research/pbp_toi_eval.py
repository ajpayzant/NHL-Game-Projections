"""Deployment / ice-time candidates against the live model, walk-forward 2023-24 .. 2026-27:
python -m research.pbp_toi_eval [full]  -> research/pbp_toi_out.txt

Stage 1 (default): only the TOI model is refitted per variant (model.fit_toi / predict_toi), so
every variant is cheap; scored on TOI MAE / bias overall, F / D, by projected-TOI tier, and the
within-player slope (actual TOI deviation from his player-season mean on projected deviation;
1.0 = swings sized right). Stage 2 ('full'): the full model for the stage-1 winners, carrying
the TOI change into SOG / G / A / PTS / PPP deviance.

Variants change model._share_X for the EV share only (PP / PK untouched), using columns from
research/_cache/pbp/toi_feats.parquet (research/pbp_toi_feats.py).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import backtest as B
import model

OUT = Path(__file__).with_name("pbp_toi_out.txt")
CACHE = Path(__file__).parent / "_cache"
log = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


f = pd.read_parquet(CACHE / "ft_last.parquet")
tf = pd.read_parquet(CACHE / "pbp" / "toi_feats.parquet")
f = f.merge(tf, on=["game_id", "player"], how="left")
ORIG = model._share_X
MID_VOL = float(f.team_vol.median())


def make(kind: str):
    """A replacement for model._share_X implementing one variant (EV share only, except 'allw25')."""
    def share_X(d, st, slot_col):
        X = ORIG(d, st, slot_col)
        if kind.startswith("allw25"):                # abnormal games down-weighted in every short share
            col = {"ev": "ev_share_4w25", "pp": "pp_share_4w25", "sh": "sh_share_4w25"}[st]
            X["own_4"] = d[col].fillna(X["slot"])
            if kind == "allw25+16":
                c16 = {"ev": "ev_share_16w25", "pp": "pp_share_16w25", "sh": "sh_share_16w25"}[st]
                X["own_16"] = d[c16].fillna(X["slot"])
            if kind == "allw25s" and st == "ev":      # + line stability
                s = np.log1p(d.streak.clip(0, 30)).fillna(0.0)
                X["slot_streak"], X["own4_streak"] = X["slot"] * s, X["own_4"] * s
            return X
        if kind.startswith("slotfix") and st == "ev":   # last game abnormal: his usual slot, not last game's
            k = float(kind.split("=")[1]) if "=" in kind else 1.0
            w = d.prev_abn.fillna(0) * k
            X["own_4"] = d.ev_share_4w25.fillna(X["slot"])
            X["slot"] = X["slot"] * (1 - w) + d.slot_usual.fillna(X["slot"]) * w
            return X
        if st != "ev" or kind == "base":
            return X
        slot = X["slot"]
        if kind.startswith("own4="):              # swap the 4-game share for another column
            X["own_4"] = d[kind[5:]].fillna(slot)
        elif kind == "slot_usual":
            X["slot_usual"] = d.slot_usual.fillna(slot)
        elif kind == "shift":
            for c in ("sh_n_rel", "sh_len_rel", "long_rel"):
                X[c] = np.log(d[c].clip(0.5, 2)).fillna(0.0) * X["own_16"]
        elif kind == "vol":
            v = (d.team_vol - MID_VOL).fillna(0.0)
            X["slot_vol"], X["own4_vol"] = slot * v, X["own_4"] * v
        elif kind == "streak":
            s = np.log1p(d.streak.clip(0, 30)).fillna(0.0)
            X["slot_streak"], X["own4_streak"] = slot * s, X["own_4"] * s
        elif kind.startswith("combo:"):
            for part in kind[6:].split("+"):
                X = make(part)(d, st, slot_col) if part.startswith("own4=") and False else X
                if part.startswith("own4="):
                    X["own_4"] = d[part[5:]].fillna(slot)
                elif part == "slot_usual":
                    X["slot_usual"] = d.slot_usual.fillna(slot)
                elif part == "streak":
                    s = np.log1p(d.streak.clip(0, 30)).fillna(0.0)
                    X["slot_streak"], X["own4_streak"] = slot * s, X["own_4"] * s
                elif part == "shift":
                    for c in ("sh_n_rel", "sh_len_rel", "long_rel"):
                        X[c] = np.log(d[c].clip(0.5, 2)).fillna(0.0) * X["own_16"]
                elif part == "vol":
                    v = (d.team_vol - MID_VOL).fillna(0.0)
                    X["slot_vol"], X["own4_vol"] = slot * v, X["own_4"] * v
        return X
    return share_X


def toi_metrics(d: pd.DataFrame, hat: pd.Series) -> dict:
    a = d.toi / 60
    e = hat - a
    out = {"MAE": np.abs(e).mean(), "bias": e.mean(), "MAE F": np.abs(e[d.grp == "F"]).mean(), "MAE D": np.abs(e[d.grp == "D"]).mean()}
    tier = pd.cut(hat, [0, 12, 16, 20, 40], labels=["<12", "12-16", "16-20", "20+"])
    for lev in tier.cat.categories:
        out[f"MAE {lev}"] = np.abs(e[tier == lev]).mean()
    key = d.player.astype(str) + "_" + d.season.astype(str)
    n = key.map(key.value_counts())
    m = (n >= 20).to_numpy()
    dp = (hat - hat.groupby(key).transform("mean"))[m]
    da = (a - a.groupby(key).transform("mean"))[m]
    out["within slope"] = float(np.sum(dp * da) / np.sum(dp * dp))
    return out


SEASONS = (2023, 2024, 2025, 2026)
FIT = lambda yr: f[f.season.between(B.FIRST_TRAIN, yr - 1) & (f.toi > 0) & f.gp_16.gt(0)]
TEST = lambda yr: f[(f.season == yr) & (f.toi > 0) & (f.game_type == 2) & f.gp_16.gt(0)]


def stage1(kinds):
    rows = []
    for kind in kinds:
        model._share_X = make(kind)
        per = []
        for yr in SEASONS:
            co = model.fit_toi(FIT(yr))
            d = TEST(yr)
            t = model.predict_toi(d, co)
            per.append((yr, d, t.toi_hat))
        model._share_X = ORIG
        alld = pd.concat([p[1] for p in per])
        allh = pd.concat([p[2] for p in per])
        r = {"variant": kind, **toi_metrics(alld, allh)}
        for yr, d, h in per:
            r[f"MAE {yr}"] = np.abs(h - d.toi / 60).mean()
        rows.append(r)
        print(kind, round(r["MAE"], 4), flush=True)
    t = pd.DataFrame(rows).set_index("variant")
    base = t.loc["base"]
    t["vs base %"] = 100 * (t.MAE / base.MAE - 1)
    for yr in SEASONS:
        t[f"d{yr}"] = (t[f"MAE {yr}"] - base[f"MAE {yr}"]).round(4)
    return t


STATS = [("sog", "sog_hat"), ("goals", "g_hat"), ("assists", "a_hat"), ("points", "pts_hat"), ("ppp", "ppp_hat")]


def stage2(kinds):
    rows = []
    for kind in kinds:
        model._share_X = make(kind)
        parts = []
        for yr in SEASONS:
            co = model.fit(FIT(yr))
            d = TEST(yr)
            p = model.predict(d, co)
            parts.append(d[["season", "toi", "grp", "player"] + [y for y, _ in STATS]].assign(**{h: p[h] for _, h in STATS}, toi_hat=p.toi_hat))
        model._share_X = ORIG
        a = pd.concat(parts)
        r = {"variant": kind, "TOI MAE": np.abs(a.toi_hat - a.toi / 60).mean()}
        for y, h in STATS:
            r[y] = B.pois_dev(a[y], a[h])
            for yr in SEASONS:
                g = a[a.season == yr]
                r[f"{y} {yr}"] = B.pois_dev(g[y], g[h])
        rows.append(r)
        print("full", kind, flush=True)
    t = pd.DataFrame(rows).set_index("variant")
    base = t.loc["base"]
    summ = pd.DataFrame({"TOI MAE": t["TOI MAE"], **{y: 100 * (t[y] / base[y] - 1) for y, _ in STATS}})
    seas = pd.DataFrame({f"{y} {yr}": 100 * (t[f"{y} {yr}"] / base[f"{y} {yr}"] - 1) for y, _ in STATS[:1] + STATS[3:4] for yr in SEASONS})
    return t, summ, seas


if __name__ == "__main__":
    pd.set_option("display.width", 260)
    if sys.argv[1:] == ["full"]:
        kinds = ["base"] + [k for k in (OUT.with_name("pbp_toi_winners.txt").read_text().split()) if k != "base"]
        t, summ, seas = stage2(kinds)
        say("\n\nSTAGE 2: full model, walk-forward 2023-27 (deviance change vs live model, %; negative = better)")
        say(summ.round(3).to_string())
        say("\n  by season (SOG and points, % change):")
        say(seas.round(3).to_string())
        with open(OUT, "a", encoding="utf-8") as fh:
            fh.write("\n".join(log))
    else:
        if sys.argv[1:] == ["refine"]:
            kinds = ["base", "own4=ev_share_4w25", "own4=ev_share_4w10", "own4=ev_share_4m", "own4=ev_share_4m2",
                     "allw25", "allw25+16", "slotfix=1", "slotfix=0.5", "combo:own4=ev_share_4w25+streak"]
            t = stage1(kinds)
            say("\n\nSTAGE 1b: refinements of the abnormal-game weighting")
            say(t.round(4).to_string())
            with open(OUT, "a", encoding="utf-8") as fh:
                fh.write("\n".join(log))
            sys.exit()
        kinds = ["base", "own4=ev_share_h6", "own4=ev_share_h8", "own4=ev_share_h10", "own4=ev_share_4w0",
                 "own4=ev_share_4w25", "own4=ev_share_4w50", "own4=ev_share_4x25", "own4=ev_share_4x0",
                 "slot_usual", "shift", "vol", "streak"]
        t = stage1(kinds)
        say("STAGE 1: ice time only (TOI model refitted per variant; walk-forward 2023-27 regular season)")
        say(t.round(4).to_string())
        OUT.write_text("\n".join(log), encoding="utf-8")
