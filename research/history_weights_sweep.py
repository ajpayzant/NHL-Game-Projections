"""Run many history-weighting variants (3 at a time) and print the comparison table:
python -m research.history_weights_sweep round1|round2|...|table"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent / "_cache" / "hw"
PY = sys.executable
K_SOG = {"ev": 120, "pp": 40, "sh": 40}
K_GF = {"ev": 120, "pp": 30}
ROUNDS = {
    "round1": {
        "hl_rate_40": {"HL_RATE": 40}, "hl_rate_160": {"HL_RATE": 160},
        "hl_gf_40": {"HL_GF": 40}, "hl_gf_160": {"HL_GF": 160},
        "hl_ash_80": {"HL_ASSIST_SHARE": 80}, "hl_ash_320": {"HL_ASSIST_SHARE": 320},
        "hl_shoot_160": {"HL_SHOOT": 160}, "hl_shoot_640": {"HL_SHOOT": 640},
        "hl_share_2_8": {"HL_SHARE": [2, 8]}, "hl_share_4_30": {"HL_SHARE": [4, 30]}, "hl_share_8_16": {"HL_SHARE": [8, 16]},
        "gap_0": {"GAP": 0}, "gap_10": {"GAP": 10}, "gap_40": {"GAP": 40}, "gap_80": {"GAP": 80},
        "sgap_0": {"SHARE_GAP": 0}, "sgap_20": {"SHARE_GAP": 20}, "sgap_40": {"SHARE_GAP": 40},
        "k_sog_x05": {"K_SOG": {k: v / 2 for k, v in K_SOG.items()}}, "k_sog_x2": {"K_SOG": {k: v * 2 for k, v in K_SOG.items()}},
        "k_gf_x05": {"K_GF": {k: v / 2 for k, v in K_GF.items()}}, "k_gf_x2": {"K_GF": {k: v * 2 for k, v in K_GF.items()}},
        "k_ash_10": {"K_ASHARE": 10}, "k_ash_40": {"K_ASHARE": 40},
        "k_shoot_100": {"K_SHOOT": 100}, "k_shoot_400": {"K_SHOOT": 400},
        "hl_att_20": {"HL_ATTEMPTS": 20}, "hl_att_80": {"HL_ATTEMPTS": 80},
        "hl_ot_160": {"HL_ON_TARGET": 160}, "hl_ot_640": {"HL_ON_TARGET": 640},
    },
    "round2": {
        "k_gf_x3": {"K_GF": {"ev": 360, "pp": 90}}, "k_gf_x4": {"K_GF": {"ev": 480, "pp": 120}},
        "k_gf_ev240": {"K_GF": {"ev": 240, "pp": 30}}, "k_gf_pp60": {"K_GF": {"ev": 120, "pp": 60}},
        "k_gf_pp120": {"K_GF": {"ev": 120, "pp": 120}},
        "k_ash_60": {"K_ASHARE": 60}, "k_ash_80": {"K_ASHARE": 80},
        "combo_gfx2_ash40": {"K_GF": {"ev": 240, "pp": 60}, "K_ASHARE": 40},
        "combo_gfx3_ash60": {"K_GF": {"ev": 360, "pp": 90}, "K_ASHARE": 60},
        "hl_share_2_8": {"HL_SHARE": [2, 8]}, "hl_share_4_30": {"HL_SHARE": [4, 30]}, "hl_share_6_16": {"HL_SHARE": [6, 16]},
        "hl_share_3_16": {"HL_SHARE": [3, 16]}, "hl_share_4_10": {"HL_SHARE": [4, 10]},
    },
    "round3": {
        "k_gf_x6": {"K_GF": {"ev": 720, "pp": 180}}, "k_gf_x8": {"K_GF": {"ev": 960, "pp": 240}},
        "k_gf_x12": {"K_GF": {"ev": 1440, "pp": 360}}, "k_gf_ev480_pp240": {"K_GF": {"ev": 480, "pp": 240}},
        "k_gf_ev720_pp360": {"K_GF": {"ev": 720, "pp": 360}},
        "hl_share_3_12": {"HL_SHARE": [3, 12]}, "hl_share_3_24": {"HL_SHARE": [3, 24]}, "hl_share_2_16": {"HL_SHARE": [2, 16]},
        "hl_share_25_16": {"HL_SHARE": [2.5, 16]},
        "combo_gfx4_ash40": {"K_GF": {"ev": 480, "pp": 120}, "K_ASHARE": 40},
        "combo_gfx6_ash40": {"K_GF": {"ev": 720, "pp": 180}, "K_ASHARE": 40},
        "combo_gfx4_ash40_sh3": {"K_GF": {"ev": 480, "pp": 120}, "K_ASHARE": 40, "HL_SHARE": [3, 16]},
    },
    "round4": {
        "hl_share_15_16": {"HL_SHARE": [1.5, 16]}, "hl_share_2_24": {"HL_SHARE": [2, 24]},
        "combo_gfx6_ash40_sh2": {"K_GF": {"ev": 720, "pp": 180}, "K_ASHARE": 40, "HL_SHARE": [2, 16]},
        "combo_gfx4_ash40_sh2": {"K_GF": {"ev": 480, "pp": 120}, "K_ASHARE": 40, "HL_SHARE": [2, 16]},
        "combo_gfx6_ash30_sh2": {"K_GF": {"ev": 720, "pp": 180}, "K_ASHARE": 30, "HL_SHARE": [2, 16]},
        "combo_all_small": {"K_GF": {"ev": 720, "pp": 180}, "K_ASHARE": 40, "HL_SHARE": [2, 16],
                            "K_SOG": {"ev": 240, "pp": 80, "sh": 80}, "K_SHOOT": 400},
    },
}


def run(item):
    name, settings = item
    if (OUT / f"{name}.json").exists():
        return name
    r = subprocess.run([PY, "-m", "research.history_weights_run", name, json.dumps(settings)], capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONUTF8": "1"})
    if r.returncode:
        print(name, "FAILED", r.stderr[-500:], flush=True)
    else:
        print(name, "ok", flush=True)
    return name


def table(names=None) -> pd.DataFrame:
    base = json.loads((OUT / "base.json").read_text())
    rows = []
    for f in sorted(OUT.glob("*.json")):
        m = json.loads(f.read_text())
        if names and m["name"] not in names and m["name"] != "base":
            continue
        r = {"variant": m["name"]}
        for s in ("toi", "sog", "goals", "assists", "points", "ppp"):
            r[s] = 100 * (m["pooled"][s] / base["pooled"][s] - 1)
            r[f"{s} seasons better"] = sum(m[y][s] < base[y][s] for y in ("2023", "2024", "2025", "2026"))
        rows.append(r)
    t = pd.DataFrame(rows).set_index("variant")
    t["sum4 (sog+g+a+pts)"] = t[["sog", "goals", "assists", "points"]].sum(1)
    return t.sort_values("sum4 (sog+g+a+pts)")


if __name__ == "__main__":
    which = sys.argv[1]
    if which != "table":
        with ThreadPoolExecutor(3) as ex:
            list(ex.map(run, ROUNDS[which].items()))
    pd.set_option("display.width", 250)
    print(table().round(3).to_string())
