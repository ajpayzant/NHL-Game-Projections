"""Hits / blocks / faceoffs per skater-game from the raw play-by-play: python -m research.hbf_build [years...]

    research/_cache/hbf/hbf_{year}.parquet   one row per (game_id, player) who appeared in an event
        fo_w, fo_l           faceoffs won / lost (taker), by strength: fo_w_ev, fo_l_ev, fo_w_pp ... (taker's side)
        fo_w_oz/dz/nz, fo_l_oz/dz/nz   by zone from the taker's side
        hits, hits_ev/pp/sh  hits delivered;  hit_tkn  hits taken
        blk, blk_ev/pp/sh    shots blocked (blocker's side strength)
    research/_cache/hbf/team_{year}.parquet  one row per team-game: faceoffs (both teams take every
        draw, so team fo = game fo), fo_w, hits, hits_tkn, blk, opp attempts (sog+miss+block+goal) by strength

Research only; nothing in the live tool reads it.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

import config as C
import fetch
import parse

OUT = Path(__file__).parent / "_cache" / "hbf"
ATT = {"shot-on-goal", "missed-shot", "blocked-shot", "goal"}


def game(year: int, gid: int):
    try:
        pbp = fetch.read_raw(year, gid, "pbp")
    except (FileNotFoundError, OSError):
        return [], []
    home, away = pbp["homeTeam"], pbp["awayTeam"]
    ab = {home["id"]: home["abbrev"], away["id"]: away["abbrev"]}
    other = {home["id"]: away["id"], away["id"]: home["id"]}
    team_of = {r["playerId"]: r["teamId"] for r in pbp["rosterSpots"]}
    P = defaultdict(lambda: defaultdict(int))
    T = {t: defaultdict(int) for t in ab}

    def st(code, tid):
        f, a, oe, te = parse._situation(code, tid == home["id"])
        return parse.strength(f, a, oe, te)

    for p in pbp["plays"]:
        pd_ = p["periodDescriptor"]
        if pd_["periodType"] == "SO":
            break
        k = p["typeDescKey"]
        d = p.get("details") or {}
        code = p.get("situationCode", "")
        if k == "faceoff":
            w, l, z = d.get("winningPlayerId"), d.get("losingPlayerId"), d.get("zoneCode")
            wt = team_of.get(w, d.get("eventOwnerTeamId"))
            if wt not in ab:
                continue
            lt = other[wt]
            for t in ab:
                T[t]["fo"] += 1
            T[wt]["fo_w"] += 1
            zl = {"O": "dz", "D": "oz", "N": "nz"}.get(z)
            zw = {"O": "oz", "D": "dz", "N": "nz"}.get(z)
            if w:
                P[w]["fo_w"] += 1; P[w][f"fo_w_{st(code, wt)}"] += 1
                if zw: P[w][f"fo_w_{zw}"] += 1
            if l:
                P[l]["fo_l"] += 1; P[l][f"fo_l_{st(code, lt)}"] += 1
                if zl: P[l][f"fo_l_{zl}"] += 1
        elif k == "hit":
            h, v = d.get("hittingPlayerId"), d.get("hitteePlayerId")
            ht = team_of.get(h, d.get("eventOwnerTeamId"))
            if ht not in ab:
                continue
            T[ht]["hits"] += 1; T[other[ht]]["hits_tkn"] += 1
            if h:
                P[h]["hits"] += 1; P[h][f"hits_{st(code, ht)}"] += 1
            if v:
                P[v]["hit_tkn"] += 1
        if k in ATT:
            shooter = d.get("shootingPlayerId") or d.get("scoringPlayerId")
            at = team_of.get(shooter, d.get("eventOwnerTeamId"))
            if k == "blocked-shot" and d.get("reason") == "teammate-blocked":
                continue  # not a block by the defence
            if at not in ab:
                continue
            dt = other[at]
            s = st(code, dt)
            T[dt][f"att_ag_{s}"] += 1
            if k == "blocked-shot":
                b = d.get("blockingPlayerId")
                T[dt]["blk"] += 1
                if b:
                    P[b]["blk"] += 1; P[b][f"blk_{s}"] += 1
    prow = [{"game_id": gid, "player": q, "team": ab.get(team_of.get(q)), **dict(v)} for q, v in P.items()]
    trow = [{"game_id": gid, "team": ab[t], "opp": ab[other[t]], "is_home": t == home["id"],
             "rink": home["abbrev"], **dict(v)} for t, v in T.items()]
    return prow, trow


def season(year: int):
    gids = sorted({int(f.name.split("_")[0]) for f in (C.RAW / str(year)).glob("*_pbp.json.gz")})
    pr, tr = [], []
    for g in gids:
        a, b = game(year, g)
        pr += a; tr += b
    p = pd.DataFrame(pr).fillna(0)
    t = pd.DataFrame(tr).fillna(0)
    for df in (p, t):
        for c in df.columns:
            if c not in ("team", "opp", "rink", "is_home") and df[c].dtype == float:
                df[c] = df[c].astype("int64")
    OUT.mkdir(parents=True, exist_ok=True)
    p.to_parquet(OUT / f"hbf_{year}.parquet", index=False)
    t.to_parquet(OUT / f"team_{year}.parquet", index=False)
    return year, len(t) // 2, len(p)


if __name__ == "__main__":
    years = [int(y) for y in sys.argv[1:]] or sorted(int(p.name) for p in C.RAW.iterdir() if p.is_dir())
    with ProcessPoolExecutor(4) as ex:
        for y, g, n in ex.map(season, years):
            print(y, g, "games", n, "player rows", flush=True)
