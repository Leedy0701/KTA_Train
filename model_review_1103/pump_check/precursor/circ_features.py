"""
    python circ_features.py circ_hourly.csv
순환(대기) 운전 지표 — 모델이 판정하지 않는 구간. cache/raw/pump 일별 CSV (Pump_Run 포함).

순환 = Pump_Run 1, BuildUp 0, Hz == circ_hz 가 10초 이상 이어진 틱 (앞 10초 버림).
시간별 중앙값: FT, PT, FT/Hz, K = PT/FT^2*1e5, 그리고 '지령 대비 토출' = FT / (Hz * r) (Run=1 & Hz>0 전체 틱).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REVIEW = Path(r"c:/Users/Home/KTA/KTA_Train/model_review_1103")
RAW = REVIEW / "cache" / "raw" / "pump"
BASE = REVIEW / "backend" / "models" / "pump_cycle" / "baseline"
OUT = Path(sys.argv[1])

TARGETS = {
    "P1": ("2026-09-11", "2026-10-17"),     # HD1-1 사슬 P09~P12
    "I1": ("2026-09-11", "2026-10-17"),
    "P2": ("2026-09-28", "2026-10-26"),
    "I2": ("2026-09-28", "2026-10-26"),
    "P7": ("2026-09-11", "2026-11-14"),     # P07·P08 (09-13·14) ~ P06 (11-13)
    "I7": ("2026-09-11", "2026-11-14"),
    "P6": ("2026-10-25", "2026-11-18"),
    "I6": ("2026-10-25", "2026-11-18"),
}
settings = json.load(open(REVIEW / "backend/models/pump_cycle/pump_settings.json", encoding="utf-8"))

rows = []
for day in pd.date_range("2026-09-11", "2026-11-17"):
    f = RAW / f"{day:%Y-%m-%d}.csv"
    pumps = [p for p, (s, e) in TARGETS.items() if pd.Timestamp(s) <= day < pd.Timestamp(e)]
    if not f.exists() or not pumps:
        continue
    cols = ["Time"] + [f"{k}_{p}" for p in pumps for k in
                       ("Pump_Run", "Pump_BuildUp", "Hz_Out", "Scale_Out___FT", "Scale_Out___PT")]
    df = pd.read_csv(f, usecols=lambda c: c in cols, encoding="utf-8-sig")
    df["Time"] = pd.to_datetime(df.Time, format="ISO8601")
    df = df.set_index("Time").ffill()
    for p in pumps:
        r = json.load(open(BASE / f"{p}.json", encoding="utf-8"))["r"]
        circ = settings["pumps"][p].get("circ_hz", settings["params"]["CIRC_HZ"])
        run, bu, hz = df[f"Pump_Run_{p}"], df[f"Pump_BuildUp_{p}"], df[f"Hz_Out_{p}"]
        ft, pt = df[f"Scale_Out___FT_{p}"], df[f"Scale_Out___PT_{p}"].where(lambda x: x < 32768)
        st = (run == 1) & (bu == 0) & (hz == circ)
        grp = (st != st.shift()).cumsum()
        t0 = df.index.to_series().groupby(grp).transform("first")
        ok = st & ((df.index.to_series() - t0).dt.total_seconds() >= 10)
        on = (run == 1) & (hz > 0)
        on_ok = on & (on.astype(int).groupby((on != on.shift()).cumsum()).cumcount() >= 20)  # 10초 이상 켜진 뒤
        d = pd.DataFrame({"ft": ft, "pt": pt, "hz": hz, "ok": ok, "on": on_ok})
        d["ratio"] = d.ft / (d.hz * r)
        for h, g in d.groupby(d.index.floor("h")):
            c = g[g.ok]
            o = g[g.on]
            rows.append({"pump": p, "hour": h,
                         "circ_n": len(c),
                         "circ_ft": c.ft.median() if len(c) else np.nan,
                         "circ_pt": c.pt.median() if len(c) else np.nan,
                         "circ_K": (c.pt / c.ft ** 2 * 1e5).median() if len(c) else np.nan,
                         "circ_fthz": (c.ft / c.hz).median() if len(c) else np.nan,
                         "on_n": len(o),
                         "ratio_med": o.ratio.median() if len(o) else np.nan,
                         "ratio_min": o.ratio.rolling(20).median().min() if len(o) >= 20 else np.nan})
    print(day.date(), pumps, flush=True)

pd.DataFrame(rows).to_csv(OUT, index=False)
