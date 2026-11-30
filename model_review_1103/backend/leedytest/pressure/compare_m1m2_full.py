"""방법 1′ (Q = SV, 대표 Hz 틱) vs 방법 2 (Q = FT) — 학습 = 09-13 ~ 데이터 끝(11-19) 전 기간.

    python model_review_1103/backend/leedytest/pressure/compare_m1m2_full.py

식: P = A·Q² + B·μ(T)·Q + C. 대표값은 운영 전처리 그대로 (compare_m1m2.py 와 같음). 참고로 Q = Hz × r 도 같이.
이상치 제거
 1) 규칙: 판정에서 빠지는 사이클(flag_any: 알람·정지·수집 간격), FT·Hz·SV ≤ 0, 주된 안정 출처가 아닌 사이클,
    09-27 (연휴 중 Auto-Cal, 재료 26 ~ 33℃) · P7 유량계 고장 구간 — eval_pressure.load_pump 와 같음
 2) 맞출 때: _robust_lstsq — 상대잔차가 중앙값에서 5·MAD 밖인 사이클을 빼고 다시 맞춤 (운영 기준선과 같은 방법)
평가: 일 단위 5겹 교차검증(날짜를 돌려 담아 한 묶음씩 빼고 맞춘 뒤 뺀 날 예측). 따로 떼어 둔 테스트 구간은 없다.
     RMSE 는 전체와 '맞출 때 이상치로 빠진 사이클을 뺀 것' 둘 다. 월별 치우침(9·10·11월)으로 시간에 따른 변화를 본다.
출력: compare_m1m2_full.csv, 14_방법1_2_전기간.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_pressure as ev  # noqa: E402
from compare_m1m2 import SVS, X  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
START = pd.Timestamp("2026-09-13")
METHODS = {"ref": "Qe", "m1s": "Qs2", "m2": "Qm"}
KO = {"ref": "참고: 운영 (Q=Hz×r)", "m1s": "방법 1′ (Q=SV)", "m2": "방법 2 (Q=FT)"}
COL = {"ref": "#a3a29d", "m1s": "#2a78d6", "m2": "#eb6834"}


def main():
    sv = pd.read_pickle(SVS)
    sv["key"] = sv.pump + "|" + sv.t.dt.round("10ms").astype(str)
    svmap = sv.drop_duplicates("key").set_index("key").SV_stable
    c = pd.concat([pd.read_pickle(ev.SRC), pd.read_pickle(ev.LEEDY / "data" / "pressure" / "cycles_early.pkl")],
                  ignore_index=True).drop_duplicates(subset=["pump", "t_start"])
    rows = []
    for p in ev.PUMPS:
        d, b = ev.load_pump(c, p)
        d = d[(d.t >= START) & (d.SV_class > 0)].copy()
        d["SV_stable"] = (p + "|" + d.t.dt.round("10ms").astype(str)).map(svmap).fillna(d.SV_class).to_numpy()
        d["Qs2"] = d.SV_stable / 1000
        days = np.sort(d.day.unique())
        fid = d.day.map({x: i % 5 for i, x in enumerate(days)}).to_numpy()
        y = d.PT.to_numpy()
        month = d.t.dt.month.to_numpy()
        for m, q in METHODS.items():
            Xd = X(d, q)
            coef, keep = ev.robust_lstsq(Xd, y)
            cv = np.full(len(d), np.nan)
            cvkeep = np.zeros(len(d), bool)
            for i in range(5):
                tr = fid != i
                cc, kk = ev.robust_lstsq(Xd[tr], y[tr])
                cv[~tr] = Xd[~tr] @ cc
            fitted = Xd @ coef
            err = y - cv
            ratio = y / cv
            r = {"pump": p, "material": b["material"], "method": m, "n": len(d), "days": len(days),
                 "T_range_C": f"{d.T_C.quantile(0.01):.1f}~{d.T_C.quantile(0.99):.1f}",
                 "outlier_%": float((~keep).mean() * 100),
                 "coef_C": coef[0], "coef_B": coef[1], "coef_A": coef[2],
                 "fit_rmse_inlier_bar": float(np.sqrt(np.mean((y[keep] - fitted[keep]) ** 2))),
                 "cv_rmse_bar": float(np.sqrt(np.mean(err ** 2))),
                 "cv_rmse_inlier_bar": float(np.sqrt(np.mean(err[keep] ** 2))),
                 "cv_mae_bar": float(np.median(np.abs(err))),
                 "cv_spread_%": ev.spread(ratio) * 100, "cv_big_err_%": float((np.abs(err) > 10).mean() * 100),
                 "temp_slope_%/C": ev.temp_slope(d[keep], y[keep] / fitted[keep])}
            r["cv_hz_range_%p"], _ = ev.hz_level_range(d, ratio, 200)
            r["daily_hz_range_%p"], _ = ev.daily_hz_range(d, ratio)
            for mo, name in ((9, "9월"), (10, "10월"), (11, "11월")):
                s = month == mo
                r[f"bias_{name}_%"] = float((np.median(y[s] / fitted[s]) - 1) * 100) if s.any() else np.nan
            rows.append(r)
        print(p, len(d), "사이클", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "compare_m1m2_full.csv", index=False, encoding="utf-8-sig")

    mets = [("cv_rmse_inlier_bar", "교차검증 RMSE — 이상치 뺀 사이클 (bar)"), ("cv_rmse_bar", "교차검증 RMSE — 전체 (bar)"),
            ("cv_spread_%", "교차검증 비율 퍼짐 (%)"), ("cv_big_err_%", "교차검증 |오차| > 10 bar 사이클 비율 (%)"),
            ("daily_hz_range_%p", "하루 안 Hz 단계 사이 편향 (%p)"), ("temp_slope_%/C", "온도 기울기 (%/℃, 0 이 좋음)")]
    fig, axes = plt.subplots(len(mets), 1, figsize=(15, 2.5 * len(mets)), sharex=True)
    x = np.arange(len(ev.PUMPS))
    for ax, (mt, title) in zip(axes, mets):
        for k, m in enumerate(METHODS):
            v = R[R.method == m].set_index("pump").reindex(ev.PUMPS)[mt]
            ax.bar(x + (k - 1) * 0.27, v, 0.25, color=COL[m], label=KO[m], zorder=2)
        ax.axhline(0, color="#52514e", lw=0.6)
        ax.set_title(title, loc="left", fontsize=9.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#ecebe7", lw=0.6)
    axes[0].legend(fontsize=8, frameon=False, ncol=3, loc="upper left")
    axes[-1].set_xticks(x, [f"{p}\n{R[R.pump == p].material.iloc[0]}" for p in ev.PUMPS], fontsize=9)
    fig.suptitle("방법 1′ (Q = SV) vs 방법 2 (Q = FT) — 학습 09-13 ~ 11-19 전 기간, 이상치 제거 (막대 낮을수록 좋음)", x=0.01,
                 ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "14_방법1_2_전기간.png", dpi=100)

    pd.set_option("display.width", 260)
    for mt in ["cv_rmse_inlier_bar", "cv_rmse_bar", "cv_mae_bar", "cv_spread_%", "cv_big_err_%", "cv_hz_range_%p",
               "daily_hz_range_%p", "temp_slope_%/C", "outlier_%", "bias_9월_%", "bias_10월_%", "bias_11월_%"]:
        print("\n==", mt)
        print(R.pivot(index="pump", columns="method", values=mt).reindex(ev.PUMPS)[list(METHODS)].round(3).to_string())
    print(R[R.method == "m1s"][["pump", "n", "days", "T_range_C"]].to_string(index=False))


if __name__ == "__main__":
    main()
