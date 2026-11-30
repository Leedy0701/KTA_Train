"""
    python startup_delay.py .   # → startups.csv, dry_runs.csv
가동 지령 ON 뒤 토출이 올라오기까지 걸린 시간 — 펌프 14대, 전 기간 (cache/raw/pump, Pump_Run 포함).

기동 = Pump_Run 0→1. 토출 확립 = FT ≥ 0.7 × Hz × r 가 처음 5초 이어진 시각. 지령이 그 전에 꺼지면 '미확립'.
또 지령 ON(30초 경과 후) 동안 FT < 0.3 × Hz × r 가 이어진 구간(무토출 구간)도 센다.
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
PUMPS = [f"{m}{i}" for i in range(1, 8) for m in "PI"]
R = {p: json.load(open(BASE / f"{p}.json", encoding="utf-8"))["r"] for p in PUMPS}

starts, dry = [], []
for f in sorted(RAW.glob("2026-*.csv")):
    cols = ["Time"] + [f"{k}_{p}" for p in PUMPS for k in ("Pump_Run", "Hz_Out", "Scale_Out___FT", "Scale_Out___PT")]
    df = pd.read_csv(f, usecols=lambda c: c in cols, encoding="utf-8-sig")
    if "Pump_Run_P1" not in df:
        continue
    t = pd.to_datetime(df.pop("Time"), format="ISO8601").to_numpy()
    df = df.ffill()
    for p in PUMPS:
        run = df[f"Pump_Run_{p}"].fillna(0).to_numpy() > 0
        hz = df[f"Hz_Out_{p}"].to_numpy(float)
        ft = df[f"Scale_Out___FT_{p}"].to_numpy(float)
        pt = df[f"Scale_Out___PT_{p}"].to_numpy(float)
        ratio = ft / np.where(hz > 0, hz * R[p], np.nan)
        edges = np.flatnonzero(np.diff(run.astype(int)) != 0) + 1
        bounds = np.r_[0, edges, len(run)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if not run[a]:
                continue
            ts = (t[a:b] - t[a]) / np.timedelta64(1, "s")
            ok = ratio[a:b] >= 0.7
            # 5초 이어진 첫 시각
            est = np.nan
            if ok.any():
                run_id = np.cumsum(~ok)
                for k in np.flatnonzero(ok):
                    same = (run_id == run_id[k]) & ok
                    last = np.flatnonzero(same)[-1]
                    if ts[last] - ts[k] >= 5:
                        est = ts[k]
                        break
            starts.append({"pump": p, "t_on": t[a], "dur_s": ts[-1], "t_flow_s": est,
                           "pre_pt": pt[a - 1] if a > 0 else np.nan, "hz": np.nanmedian(hz[a:b])})
            # 무토출 구간: 지령 30초 경과 뒤 ratio<0.3 이 10초 이상
            low = (ratio[a:b] < 0.3) & (ts >= 30) & (hz[a:b] > 0)
            if low.any():
                grp = np.cumsum(np.r_[True, np.diff(low.astype(int)) != 0])
                for gid in np.unique(grp[low]):
                    idx = np.flatnonzero((grp == gid) & low)
                    L = ts[idx[-1]] - ts[idx[0]]
                    if L >= 10:
                        dry.append({"pump": p, "t0": t[a + idx[0]], "len_s": L,
                                    "ft_med": np.median(ft[a + idx]), "pt_med": np.median(pt[a + idx]),
                                    "hz": np.median(hz[a + idx]), "ratio_med": np.nanmedian(ratio[a + idx])})
    print(f.stem, len(starts), len(dry), flush=True)

pd.DataFrame(starts).to_csv(OUT / "startups.csv", index=False)
pd.DataFrame(dry).to_csv(OUT / "dry_runs.csv", index=False)
