"""Referees per game from the NHL right-rail endpoint -> research/_cache/pbp/refs.parquet.

    python -m research.pbp_refs_fetch
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import config as C
import fetch

OUT = Path(__file__).parent / "_cache" / "pbp" / "refs.parquet"


def one(gid):
    try:
        d = fetch.get_json(f"https://api-web.nhle.com/v1/gamecenter/{gid}/right-rail")
        refs = sorted(r["fullName"]["default"] for r in (d.get("gameInfo") or {}).get("referees", []))
        return {"game_id": gid, "ref1": refs[0] if refs else None, "ref2": refs[1] if len(refs) > 1 else None}
    except Exception:
        return {"game_id": gid, "ref1": None, "ref2": None}


if __name__ == "__main__":
    tg = pd.read_parquet(C.LAKE / "team_games.parquet", columns=["game_id"])
    gids = sorted(tg.game_id.unique())
    done = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame(columns=["game_id", "ref1", "ref2"])
    todo = [g for g in gids if g not in set(done.dropna().game_id)]
    with ThreadPoolExecutor(8) as ex:
        rows = list(ex.map(one, todo))
    out = pd.concat([done.dropna(), pd.DataFrame(rows)]).drop_duplicates("game_id", keep="last")
    out.to_parquet(OUT, index=False)
    print(f"{len(out):,} games, {out.ref1.notna().mean():.1%} with referees")
