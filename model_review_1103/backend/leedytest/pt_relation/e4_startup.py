"""E4 기동 순간 — BuildUp 이 켜질 때 Hz·FT·PT 가 각각 언제 오르나 (틱 0.5초, 기록점 보간).

    python model_review_1103/backend/leedytest/pt_relation/e4_startup.py

입력: cache/raw/pump/2026-10-01.csv · 10-02 (원시 틱). 사이클마다 켜짐 직전 값 → 안정값(켜진 뒤 4~8초 중앙값) 사이
10%·50%·90% 를 처음 지나는 시각(켜짐 기준 초). 같은 값이 이어지는 틱(ffill)은 빼고 기록점 사이를 직선 보간.
압력이 회전수를 따른다면 PT 는 Hz 와 같이, 실제 유량을 따른다면 FT 와 같이 오른다.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[2] / "cache" / "raw" / "pump"      # model_review_1103/cache/raw/pump
PUMPS = ["P1", "I1", "P2", "I2", "P7", "I7"]
DAYS = ["2026-10-01", "2026-10-02"]


def cross(t, v, level):
    keep = np.r_[True, np.diff(v) != 0]
    t, v = t[keep], v[keep]
    hit = np.where(v >= level)[0]
    if len(hit) == 0 or hit[0] == 0:
        return np.nan
    i = hit[0]
    return float(t[i - 1] + (level - v[i - 1]) / (v[i] - v[i - 1]) * (t[i] - t[i - 1]))


def main():
    cols = ["Time"] + [f"{k}_{p}" for p in PUMPS for k in ("Pump_BuildUp", "Hz_Out", "Scale_Out___FT", "Scale_Out___PT")]
    df = pd.concat([pd.read_csv(RAW / f"{d}.csv", usecols=lambda c: c in cols, encoding="utf-8-sig") for d in DAYS])
    df["Time"] = pd.to_datetime(df.Time, format="ISO8601")
    df = df.sort_values("Time").reset_index(drop=True)
    t_all = (df.Time - df.Time.iloc[0]).dt.total_seconds().to_numpy()
    rows = []
    for p in PUMPS:
        bu = df[f"Pump_BuildUp_{p}"].fillna(0).to_numpy() > 0
        sig = {k: df[f"{c}_{p}"].to_numpy(float) for k, c in (("Hz", "Hz_Out"), ("FT", "Scale_Out___FT"), ("PT", "Scale_Out___PT"))}
        sig["PT"] = np.where(sig["PT"] > 32767, sig["PT"] - 65536, sig["PT"])
        on = np.where(bu[1:] & ~bu[:-1])[0] + 1
        for s in on:
            e = s
            while e < len(bu) and bu[e]:
                e += 1
            t = t_all[s - 1:e] - t_all[s]
            if t[-1] < 8:
                continue
            r = {"pump": p}
            for k, v in sig.items():
                x = v[s - 1:e]
                lo, hi = x[0], np.nanmedian(x[(t >= 4) & (t <= 8)])
                if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo <= 0:
                    r = None
                    break
                for q in (0.1, 0.5, 0.9):
                    r[f"{k}_t{int(q * 100)}"] = cross(t, x, lo + q * (hi - lo))
            if r:
                rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "e4_startup_cycles.csv", index=False, encoding="utf-8-sig")
    s = R.groupby("pump").median().reindex(PUMPS).round(2)
    s.insert(0, "n", R.groupby("pump").size())
    s.to_csv(HERE / "e4_startup.csv", encoding="utf-8-sig")
    # 사이클마다 PT 50% 시각이 FT 50% 와 Hz 50% 중 어디에 더 가까운가
    R["PT-FT_t50"] = R.PT_t50 - R.FT_t50
    R["PT-Hz_t50"] = R.PT_t50 - R.Hz_t50
    cmp = R.groupby("pump")[["PT-FT_t50", "PT-Hz_t50"]].median().reindex(PUMPS).round(2)
    cmp.to_csv(HERE / "e4_startup_lag.csv", encoding="utf-8-sig")
    print(s.to_string())
    print(cmp.to_string())


if __name__ == "__main__":
    main()
