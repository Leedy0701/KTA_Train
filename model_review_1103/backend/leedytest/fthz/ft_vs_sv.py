"""증압 사이클마다 FT 의 최대 · 평균 · 중앙값 중 어느 것이 목표 유량 SV 에 가장 가까운가.

    python model_review_1103/backend/leedytest/fthz/ft_vs_sv.py

입력: model_review_1103/cache/raw/pump/YYYY-MM-DD.csv (09-10 ~ 11-26, 14대)
사이클 = BuildUp 1 연속 구간 (8틱 미만 제외, 0.52초 틱). SV = 사이클 최빈값(g_s_SV_*). FT 통계는 사이클의 BuildUp 틱 전부.
참고: 모델 방식 '안정 중앙값' = 대표 Hz(최빈) 틱 중 앞 5틱을 뺀 틱의 중앙값 (pump_preprocess.cycle_features 와 같은 규칙, 사출 구분 없음).
단일 SV 사이클(사이클 안 SV 가 하나)과 다단 SV 사이클을 나눠 센다.
출력: ft_vs_sv.csv (펌프 × 구분 × 통계), ft_vs_sv_cycles_P1.csv, 06_FT통계_SV_P1.png
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[2] / "cache" / "raw" / "pump"
PUMPS = ["P1", "I1", "P2", "I2", "P3", "I3", "P4", "I4", "P5", "I5", "P6", "I6", "P7", "I7"]
STATS = ["max", "mean", "median"]
KO = {"max": "최대", "mean": "평균", "median": "중앙값", "stable_median": "안정 중앙값(모델 방식)"}


def mode(a):
    v, n = np.unique(a[np.isfinite(a)], return_counts=True)
    return v[np.argmax(n)] if len(v) else np.nan


def one_day(f):
    cols = ["Time"] + [f"{k}_{p}" for p in PUMPS for k in ("Pump_BuildUp", "Hz_Out", "Scale_Out___FT", "g_s_SV")]
    df = pd.read_csv(f, usecols=lambda c: c in cols, encoding="utf-8-sig")
    df["Time"] = pd.to_datetime(df.Time, format="ISO8601")
    df = df.sort_values("Time").drop_duplicates("Time")
    t = df.Time.to_numpy()
    rows = []
    for p in PUMPS:
        bu = df[f"Pump_BuildUp_{p}"].fillna(0).to_numpy() > 0
        hz, ft, sv = (df[f"{k}_{p}"].to_numpy(float) for k in ("Hz_Out", "Scale_Out___FT", "g_s_SV"))
        edge = np.diff(np.r_[0, bu.astype(int), 0])
        for s, e in zip(np.where(edge == 1)[0], np.where(edge == -1)[0]):
            if e - s < 8:
                continue
            f_, v_, h_ = ft[s:e], sv[s:e], hz[s:e]
            svm = mode(v_)
            if not (svm > 0) or not np.isfinite(f_).any():
                continue
            hc = mode(h_)
            idx = np.where(h_ == hc)[0]
            st = f_[idx[5:]] if len(idx) > 8 else np.array([np.nan])
            rows.append((p, t[s], (t[e - 1] - t[s]) / np.timedelta64(1, "s"), svm, int(len(np.unique(v_[np.isfinite(v_)]))),
                         np.nanmax(f_), np.nanmean(f_), np.nanmedian(f_), np.nanmedian(st)))
    return rows


def main():
    files = sorted(RAW.glob("2026-*.csv"))
    with ProcessPoolExecutor(14) as ex:
        res = list(ex.map(one_day, files))
    c = pd.DataFrame([r for d in res for r in d],
                     columns=["pump", "t", "dur_s", "SV", "n_sv", "max", "mean", "median", "stable_median"])
    c["kind"] = np.where(c.n_sv > 1, "다단 SV", "단일 SV")
    allst = STATS + ["stable_median"]
    for s in allst:
        c[f"err_{s}"] = (c[s] / c.SV - 1) * 100
    err3 = np.abs(c[[f"err_{s}" for s in STATS]].to_numpy())
    c["closest"] = np.array(STATS)[np.argmin(np.where(np.isnan(err3), np.inf, err3), axis=1)]
    c[c.pump == "P1"].to_csv(HERE / "ft_vs_sv_cycles_P1.csv", index=False, encoding="utf-8-sig")

    rows = []
    for (p, k), g in c.groupby(["pump", "kind"]):
        for s in allst:
            e = g[f"err_{s}"].dropna()
            rows.append({"pump": p, "구분": k, "사이클": len(g), "통계": KO[s],
                         "치우침 중앙값 %": round(e.median(), 2), "|오차| 중앙값 %": round(e.abs().median(), 2),
                         "퍼짐 (1.4826·MAD) %": round(1.4826 * (e - e.median()).abs().median(), 2),
                         "가장 가까운 비율 %": round((g.closest == s).mean() * 100, 1) if s in STATS else np.nan})
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "ft_vs_sv.csv", index=False, encoding="utf-8-sig")

    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    g = c[(c.pump == "P1") & (c.kind == "단일 SV")]
    fig, ax = plt.subplots(figsize=(13, 5))
    bins = np.linspace(-15, 10, 251)
    for s, col in zip(allst, ["#eb6834", "#1baf7a", "#2a78d6", "#0b0b0b"]):
        e = g[f"err_{s}"].dropna().clip(-15, 10)
        ax.hist(e, bins=bins, histtype="step", lw=1.8 if s != "stable_median" else 1.2, color=col,
                ls="-" if s != "stable_median" else "--",
                label=f"{KO[s]}  (치우침 {e.median():+.2f}%, |오차| 중앙 {e.abs().median():.2f}%)")
    ax.axvline(0, color="#52514e", lw=0.8)
    ax.set_xlabel("FT 통계 ÷ SV − 1 (%)  (−15 ~ +10 에서 잘림)", fontsize=9)
    ax.set_ylabel("사이클 수", fontsize=9)
    ax.legend(fontsize=9, frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"P1 단일 SV 증압 사이클 {len(g):,}개 — FT 통계와 목표 유량 SV 의 차이", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(HERE / "06_FT통계_SV_P1.png", dpi=100)

    pd.set_option("display.width", 220)
    show = R[R.구분 == "단일 SV"].pivot(index="pump", columns="통계", values="|오차| 중앙값 %").reindex(PUMPS)
    show2 = R[R.구분 == "단일 SV"].pivot(index="pump", columns="통계", values="치우침 중앙값 %").reindex(PUMPS)
    show3 = R[(R.구분 == "단일 SV") & R["가장 가까운 비율 %"].notna()].pivot(index="pump", columns="통계", values="가장 가까운 비율 %").reindex(PUMPS)
    print("단일 SV — |오차| 중앙값 %"); print(show.to_string())
    print("단일 SV — 치우침 중앙값 %"); print(show2.to_string())
    print("단일 SV — 가장 가까운 비율 %"); print(show3.to_string())
    print(R[R.pump == "P1"].to_string(index=False))
    print(json.dumps(c.groupby(["pump", "kind"]).size().unstack().to_dict(), ensure_ascii=False))


if __name__ == "__main__":
    main()
