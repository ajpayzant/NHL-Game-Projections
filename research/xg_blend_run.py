"""In-model test of expected goals in place of actual goals, without editing features.py.

    python -m research.xg_blend_run NAME '{"GF_XG_W": 0.5, "GA_XG_W": 0.5}'

Loads features.py into memory with two research switches (both 0 = the model unchanged):
    GF_XG_W  weight of on-ice xGF in the player's on-ice goal rate (gf_pm_ev / gf_pm_pp); the
             assist share stays on actual on-ice goals
    GA_XG_W  weight of xGA in the opponent's goal suppression (supp_g)
then runs research.history_weights_run (walk-forward 2023-24..2026-27 to date) under NAME.
"""
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "features.py").read_text(encoding="utf-8")
old_gf = '        out[f"gf_pm_{s}"] = relative(f"ogf_{s}", f"ton_{s}", HL_GF, K_GF[s])\n'
new_gf = ('        pg[f"ogfx_{s}"] = (1 - GF_XG_W) * pg[f"ogf_{s}"] + GF_XG_W * pg[f"oxgf_{s}"].fillna(pg[f"ogf_{s}"])\n'
          '        out[f"gf_pm_{s}"] = relative(f"ogfx_{s}", f"ton_{s}", HL_GF, K_GF[s])\n')
old_ga = '    tg["ga_all"] = tg.goals_against\n'
new_ga = ('    tg["ga_all"] = (1 - GA_XG_W) * tg.goals_against + GA_XG_W * (tg.xga_ev + tg.xga_pp + tg.xga_sh).fillna(tg.goals_against)\n')
assert src.count(old_gf) == 1 and src.count(old_ga) == 1, "features.py changed; update the patch"
src = src.replace(old_gf, new_gf).replace(old_ga, new_ga)
src = src.replace("\nST = (", "\nGF_XG_W = 0.0\nGA_XG_W = 0.0\nST = (", 1)
mod = types.ModuleType("features")
mod.__file__ = str(ROOT / "features.py")
sys.modules["features"] = mod
exec(compile(src, mod.__file__, "exec"), mod.__dict__)

from research import history_weights_run as H  # noqa: E402  (imports the patched features)

if __name__ == "__main__":
    H.main(sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else {})
