"""Ice time by score state and empty-net situation, from the shift chart + goal times.

    python -m research.pbp_state_build [years...]
    -> research/_cache/pbp/state_{year}.parquet, one row per skater-game:
       game_id, player, team, toi_lead / toi_tied / toi_trail (seconds, all strengths, from his
       team's side), toi_lead2 / toi_trail2 (up or down 2+), en_for (opponent's net empty, own
       goalie in), en_att (own goalie pulled), and the team's seconds in each of those states
       (team_lead, ..., team_en_for, team_en_att).
A goal at second t changes the score from second t on. Research only.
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


def game_rows(year: int, gid: int):
    try:
        pbp = fetch.read_raw(year, gid, "pbp")
        shifts = fetch.read_raw(year, gid, "shifts")["data"]
    except (FileNotFoundError, KeyError, OSError):
        return []
    offsets = parse._period_offsets(pbp)
    if not any(s.get("typeCode") == 517 and s.get("period") in offsets for s in shifts):
        return []
    ice = parse.OnIce(shifts, offsets)
    home, away = pbp["homeTeam"]["id"], pbp["awayTeam"]["id"]
    goalie_ids = {r["playerId"] for r in pbp["rosterSpots"] if r.get("positionCode") == "G"}
    n = ice.n
    diff = np.zeros(n, dtype=np.int16)  # home minus away
    for p in pbp["plays"]:
        pd_ = p["periodDescriptor"]
        if pd_["periodType"] == "SO" or pd_["number"] not in offsets or p["typeDescKey"] != "goal":
            continue
        t = offsets[pd_["number"]] + parse._secs(p.get("timeInPeriod"))
        owner = (p.get("details") or {}).get("eventOwnerTeamId")
        if t < n and owner in (home, away):
            diff[t:] += 1 if owner == home else -1
    players = ice.players
    team_arr = np.array([ice.team[q] for q in players])
    is_g = np.array([q in goalie_ids for q in players])
    g_in = {tid: ice.m[(team_arr == tid) & is_g].any(0) for tid in (home, away)}
    played = ice.m[~is_g].any(0)
    rows = []
    for tid, sign in ((home, 1), (away, -1)):
        d = diff * sign
        opp = away if tid == home else home
        masks = {"lead": d > 0, "tied": d == 0, "trail": d < 0, "lead2": d >= 2, "trail2": d <= -2,
                 "en_for": g_in[tid] & ~g_in[opp], "en_att": ~g_in[tid] & g_in[opp]}
        masks = {k: v & played for k, v in masks.items()}
        team_tot = {f"team_{k}": int(v.sum()) for k, v in masks.items()}
        for i in np.flatnonzero((team_arr == tid) & ~is_g):
            on = ice.m[i]
            r = {"game_id": gid, "player": players[i], "home": tid == home}
            r.update({("toi_" + k if not k.startswith("en") else k): int((on & v).sum()) for k, v in masks.items()})
            r.update(team_tot)
            rows.append(r)
    return rows


def _season(year: int) -> None:
    gids = sorted({int(p.name.split("_")[0]) for p in (C.RAW / str(year)).glob("*_shifts.json.gz")})
    rows = []
    for gid in gids:
        rows += game_rows(year, gid)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(OUT / f"state_{year}.parquet", index=False)
    print(f"{year}: {len(gids)} games, {len(rows):,} skater-games", flush=True)


if __name__ == "__main__":
    years = [int(y) for y in sys.argv[1:]] or list(range(2018, C.CURRENT_SEASON + 1))
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(_season, years))
