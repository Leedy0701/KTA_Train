"""보정(Auto-Cal · Gain Set) 전후에 운영 피처가 얼마나 움직였나 — 펌프 잔차 · 압력비.

    python model_review_1103/backend/leedytest/baseline_form/calib_impact.py

사건 = 같은 SV 에서 Hz 지령이 계단으로 바뀐 시각 (SV 3개 이상 동시, 앞뒤 10사이클 일정) — 사이클 데이터에서 찾은 것.
비교 = 사건 직전 N 사이클 vs 직후 N 사이클 (주된 안정 출처, 알람·정지 제외, 5일 안)
- Hz_at_SV   : 같은 SV 에서 Hz 변화 중앙값 (%)
- FT/Hz@Hz   : 같은 Hz 단계(양쪽 30사이클 이상)의 FT/Hz 변화, 사이클 가중 중앙값 (%)
- pump_resid : 운영 펌프 잔차 중앙값 변화 (%p)
- r_phys     : 운영 압력비 중앙값 변화 (%)
- PT@Hz      : 같은 Hz 단계의 PT 변화 (%)
평소 변동 = 사건 없는 날의 하루 → 다음 날 중앙값 변화 |Δ| 의 95% 분위 (같은 지표)
출력 calib_impact.csv
"""
import numpy as np
import pandas as pd

import forms as F
from eval_physics import op_day

HERE = F.HERE
N = 1500
EVENTS = [  # (펌프들, 사건 직전 마지막 사이클 이후 기준 시각, 메모)
    (["P1", "I1"], "2026-09-27 11:40", "Auto-Cal (기록)"),
    (["P1", "I1"], "2026-09-30 15:27", "Auto-Cal (기록)"),
    (["P2", "I2"], "2026-10-05 15:00", "Auto-Cal (기록)"),
    (["I1"], "2026-11-08 12:00", "Hz 계단 (주말 정지 중)"),
    (["P1", "I1"], "2026-11-09 15:26", "Hz 계단"),
    (["P6", "I6"], "2026-11-10 15:27", "Hz 계단"),
    (["I5"], "2026-11-23 15:25", "Hz 계단"),
    (["P2"], "2026-10-18 12:00", "비교: 보정 없음 (P2 FT/Hz 계단)"),
]


def main_cycles(p):
    c = F.load_all(p)
    return c[c.steady_src == F.mb.main_src(c)].sort_values("t_start")


def same_level(b, a, col):
    gb = b.groupby(b.Hz.round())[col].agg(["median", "size"])
    ga = a.groupby(a.Hz.round())[col].agg(["median", "size"])
    j = gb.join(ga, lsuffix="_b", rsuffix="_a", how="inner")
    j = j[(j.size_b >= 30) & (j.size_a >= 30)]
    if j.empty:
        return np.nan
    ch = (j.median_a / j.median_b - 1) * 100
    w = np.minimum(j.size_b, j.size_a)
    o = np.argsort(ch.to_numpy())
    cw = np.cumsum(w.to_numpy()[o])
    return float(ch.to_numpy()[o][np.searchsorted(cw, cw[-1] / 2)])


def hz_at_sv(b, a):
    gb = b.groupby("SV_class").Hz.agg(lambda x: x.round().mode()[0])
    ga = a.groupby("SV_class").Hz.agg(lambda x: x.round().mode()[0])
    j = pd.concat([gb, ga], axis=1, keys=["b", "a"]).dropna()
    return float(np.median((j.a / j.b - 1) * 100)) if len(j) else np.nan


def noise(c):
    """사건 없는 날의 하루 → 다음 날 중앙값 변화 |Δ| 95% 분위."""
    d = c.assign(day=op_day(c.t_start)).groupby("day").agg(
        pr=("pump_resid", "median"), rp=("r_phys", "median"), n=("pump_resid", "size"))
    d = d[d.n >= 200]
    return (float(d.pr.diff().abs().quantile(0.95)),
            float((d.rp.pct_change() * 100).abs().quantile(0.95)))


def main():
    rows, cache = [], {}
    for pumps, t, memo in EVENTS:
        t = pd.Timestamp(t)
        for p in pumps:
            c = cache.setdefault(p, main_cycles(p))
            b = c[(c.t_start < t) & (c.t_start >= t - pd.Timedelta(days=5))].tail(N)
            a = c[(c.t_start >= t) & (c.t_start < t + pd.Timedelta(days=5))].head(N)
            nz_pr, nz_rp = noise(c)
            rows.append({
                "pump": p, "event": t.strftime("%m-%d %H:%M"), "memo": memo, "n_b": len(b), "n_a": len(a),
                "Hz_at_SV_%": hz_at_sv(b, a),
                "FTHz_at_Hz_%": same_level(b, a, "FT_Hz"),
                "PT_at_Hz_%": same_level(b, a, "PT"),
                "pump_resid_d_%p": float(a.pump_resid.median() - b.pump_resid.median()),
                "pump_resid_noise95": nz_pr,
                "r_phys_d_%": float((a.r_phys.median() / b.r_phys.median() - 1) * 100),
                "r_phys_noise95": nz_rp,
            })
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "calib_impact.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
