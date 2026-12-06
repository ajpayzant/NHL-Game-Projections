"""Shift-chart tables for the play-by-play research: python -m research.pbp_build [years...]

    research/_cache/pbp/pairs_{year}.parquet   5v5 seconds every two skaters shared, per game
        game_id, player, other, same_team (teammate or opponent), secs
    research/_cache/pbp/shifts_{year}.parquet  per skater-game shift profile
        game_id, team, player, shifts, shift_mean, shift_median, shift_sd, shift_max, long_share
        (shifts over 60 s), ev_shifts, ev_shift_mean (shifts that are all 5v5), toi_p1/p2/p3/ot
        (seconds by period), last_shift_t (second his last shift ended), gap_mean (rest between shifts)

Built from the same on-ice matrix as parse.py (parse.OnIce): a shift covers seconds [start, end).
Shifts split by a period break are separate shifts. Research only; nothing in the live tool reads it.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import fetch
import parse

OUT = Path(__file__).parent / "_cache" / "pbp"


def game_tables(year: int, gid: int):
    try:
        pbp = fetch.read_raw(year, gid, "pbp")
        shifts = fetch.read_raw(year, gid, "shifts")["data"]
    except (FileNotFoundError, KeyError, OSError):
        return None, None
    offsets = parse._period_offsets(pbp)
    rows = [s for s in shifts if s.get("typeCode") == 517 and s.get("period") in offsets]
    if not rows:
        return None, None
    ice = parse.OnIce(shifts, offsets)
    goalie_ids = {r["playerId"] for r in pbp["rosterSpots"] if r.get("positionCode") == "G"}
    abbrev = {pbp["homeTeam"]["id"]: pbp["homeTeam"]["abbrev"], pbp["awayTeam"]["id"]: pbp["awayTeam"]["abbrev"]}
    players = ice.players
    team_arr = np.array([ice.team[q] for q in players])
    is_g = np.array([q in goalie_ids for q in players])
    ids = list(abbrev)
    if len(ids) != 2:
        return None, None
    n_sk = {t: ice.m[(team_arr == t) & ~is_g].sum(0) for t in ids}
    g_in = {t: ice.m[(team_arr == t) & is_g].any(0) for t in ids}
    five = (n_sk[ids[0]] == 5) & (n_sk[ids[1]] == 5) & g_in[ids[0]] & g_in[ids[1]]
    sk = np.flatnonzero(~is_g)
    mm = ice.m[np.ix_(sk, np.flatnonzero(five))].astype(np.int32)
    shared = mm @ mm.T
    pair_rows = []
    for a, i in enumerate(sk):
        for b, j in enumerate(sk):
            if a != b and shared[a, b] > 0:
                pair_rows.append((gid, players[i], players[j], bool(team_arr[i] == team_arr[j]), int(shared[a, b])))

    # shift profile: contiguous on-ice runs within a period
    shift_rows = []
    bounds = sorted(offsets.values()) + [ice.n]
    for i in sk:
        on = ice.m[i]
        runs, by_period = [], {}
        for k, start in enumerate(sorted(offsets.values())):
            end = min(bounds[k + 1], ice.n)
            seg = on[start:end].astype(np.int8)
            by_period[k + 1] = int(seg.sum())
            if not seg.any():
                continue
            d = np.diff(np.concatenate([[0], seg, [0]]))
            st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
            runs += [(start + a, start + b) for a, b in zip(st, en)]
        if not runs:
            continue
        lens = np.array([b - a for a, b in runs], dtype=float)
        ev = np.array([five[a:b].all() for a, b in runs])
        gaps = np.array([runs[k + 1][0] - runs[k][1] for k in range(len(runs) - 1)], dtype=float)
        shift_rows.append({"game_id": gid, "team": abbrev.get(ice.team[players[i]]), "player": players[i],
                           "shifts": len(runs), "shift_mean": lens.mean(), "shift_median": float(np.median(lens)),
                           "shift_sd": lens.std(), "shift_max": lens.max(), "long_share": float((lens > 60).mean()),
                           "ev_shifts": int(ev.sum()), "ev_shift_mean": float(lens[ev].mean()) if ev.any() else np.nan,
                           "toi_p1": by_period.get(1, 0), "toi_p2": by_period.get(2, 0), "toi_p3": by_period.get(3, 0),
                           "toi_ot": sum(v for p, v in by_period.items() if p >= 4),
                           "last_shift_t": runs[-1][1], "gap_mean": float(gaps.mean()) if len(gaps) else np.nan})
    return pair_rows, shift_rows


def _season(year: int) -> None:
    gids = sorted({int(p.name.split("_")[0]) for p in (C.RAW / str(year)).glob("*_shifts.json.gz")})
    pairs, shifts = [], []
    for gid in gids:
        pr, sh = game_tables(year, gid)
        if pr:
            pairs += pr
        if sh:
            shifts += sh
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pairs, columns=["game_id", "player", "other", "same_team", "secs"]).astype(
        {"game_id": "int64", "player": "int32", "other": "int32", "secs": "int16"}).to_parquet(OUT / f"pairs_{year}.parquet", index=False)
    pd.DataFrame(shifts).to_parquet(OUT / f"shifts_{year}.parquet", index=False)
    print(f"{year}: {len(gids)} games, {len(pairs):,} pairs, {len(shifts):,} skater-games", flush=True)


if __name__ == "__main__":
    years = [int(y) for y in sys.argv[1:]] or list(range(2018, C.CURRENT_SEASON + 1))
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(_season, years))
