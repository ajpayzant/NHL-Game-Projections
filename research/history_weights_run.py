"""One history-weighting variant, walk-forward: python -m research.history_weights_run NAME 'JSON settings'
Settings are features.py module constants set before the feature build, e.g.
    '{"HL_RATE": 160}'  '{"K_SOG": {"ev": 240, "pp": 80, "sh": 80}}'  '{"HL_SHARE": [4, 30]}'
Writes research/_cache/hw/NAME.parquet (test-season predictions + actuals) and NAME.json (metrics)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import backtest as B
import features
import model

OUT = Path(__file__).parent / "_cache" / "hw"
STATS = [("sog", "sog_hat"), ("goals", "g_hat"), ("assists", "a_hat"), ("points", "pts_hat"), ("ppp", "ppp_hat")]


def main(name: str, settings: dict) -> None:
    for k, v in settings.items():
        assert hasattr(features, k), k
        # ice-time shares: compute the new half-lives next to the defaults (the role prior and the
        # gp_16 filter need the 16-game columns), then swap them in under the model's names below
        setattr(features, k, tuple(dict.fromkeys(list(v) + [4, 16])) if k == "HL_SHARE" else v)
    t0 = time.time()
    f = B.feature_table("last")
    if "HL_SHARE" in settings:   # model._share_X reads the 4- and 16-game columns by name
        a, b = settings["HL_SHARE"]
        ren = {}
        for st in ("ev", "pp", "sh"):
            ren[f"{st}_share_{a}"], ren[f"{st}_share_{b}"] = f"{st}_share_4", f"{st}_share_16"
        ren = {k: v for k, v in ren.items() if k != v}
        f = f.drop(columns=[c for c in ren.values() if c in f]).rename(columns=ren)
    tb = time.time() - t0
    parts = []
    for yr in (2023, 2024, 2025, 2026):
        co = model.fit(f[f.season.between(B.FIRST_TRAIN, yr - 1)])
        t = f[(f.season == yr) & (f.toi > 0) & (f.game_type == 2) & f.gp_16.gt(0)]
        p = model.predict(t, co)
        parts.append(pd.concat([t[["game_id", "season", "player", "grp", "toi", "sog", "goals", "assists", "points", "ppp"]].reset_index(drop=True),
                                p[["toi_hat"] + [h for _, h in STATS]].reset_index(drop=True)], axis=1))
    d = pd.concat(parts, ignore_index=True)
    d.to_parquet(OUT / f"{name}.parquet", index=False)
    m = {"name": name, "settings": settings, "build_s": round(tb), "total_s": round(time.time() - t0)}
    for yr, g in list(d.groupby("season")) + [("pooled", d)]:
        m[str(yr)] = {"toi": float(np.abs(g.toi_hat - g.toi / 60).mean()), **{y: B.pois_dev(g[y], g[h]) for y, h in STATS}}
    (OUT / f"{name}.json").write_text(json.dumps(m, indent=1))
    print(name, "done", m["total_s"], "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else {})
