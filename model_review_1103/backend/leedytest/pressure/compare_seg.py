"""대표값 규칙을 바꾸면 방법 1′ (Q = SV) · 방법 2 (Q = FT) 가 얼마나 나아지나.

    python model_review_1103/backend/leedytest/pressure/compare_seg.py

입력: data/pressure/cycles_seg.pkl (build_cycles_seg.py — 운영 값 + 대표 Hz 구간마다 앞 틱을 뺀 값 FT/PT/SV_seg3·seg4)
식: P = A·Q² + B·μ(T)·Q + C. 학습 = 09-13 ~ 11-19 전 기간, 이상치 제거(규칙 + _robust_lstsq 5·MAD), 일 단위 5겹 교차검증.
비교 (같은 사이클 집합 — 바꾼 규칙에서 값이 나오는 사이클):
  운영 대표값 : 방법 1′ = (PT, SV 대표 Hz 틱 최빈값), 방법 2 = (PT, FT), 참고 = (PT, Hz×r)
  바꾼 대표값 : 방법 1′ = (PT_segK, SV_segK), 방법 2 = (PT_segK, FT_segK), 참고 = (PT_segK, Hz×r)   K = 3, 4
출력: compare_seg.csv, 17_대표값_개선.png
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
from compare_m1m2 import SVS  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
START = pd.Timestamp("2026-09-13")


def Xq(q, mu):
    return np.c_[np.ones_like(q), mu * q, q ** 2]


def evaluate(d, y, q, fid):
    X = Xq(q, d.mu_rel.to_numpy())
    coef, keep = ev.robust_lstsq(X, y)
    cv = np.full(len(d), np.nan)
    for i in range(5):
        tr = fid != i
        cc, _ = ev.robust_lstsq(X[tr], y[tr])
        cv[~tr] = X[~tr] @ cc
    err, ratio, fitted = y - cv, y / cv, X @ coef
    o = {"outlier_%": float((~keep).mean() * 100), "cv_rmse_inlier_bar": float(np.sqrt(np.mean(err[keep] ** 2))),
         "cv_rmse_bar": float(np.sqrt(np.mean(err ** 2))), "cv_spread_%": ev.spread(ratio) * 100,
         "cv_big_err_%": float((np.abs(err) > 10).mean() * 100), "temp_slope_%/C": ev.temp_slope(d[keep], y[keep] / fitted[keep]),
         "coef_C": coef[0], "coef_B": coef[1], "coef_A": coef[2]}
    o["daily_hz_range_%p"], _ = ev.daily_hz_range(d, ratio)
    o["cv_hz_range_%p"], _ = ev.hz_level_range(d, ratio, 200)
    return o


def main():
    c = pd.read_pickle(ev.LEEDY / "data" / "pressure" / "cycles_seg.pkl")
    sv = pd.read_pickle(SVS)
    sv["key"] = sv.pump + "|" + sv.t.dt.round("10ms").astype(str)
    svmap = sv.drop_duplicates("key").set_index("key").SV_stable
    rows = []
    for p in ev.PUMPS:
        d0, b = ev.load_pump(c, p)
        d0 = d0[(d0.t >= START) & (d0.SV_class > 0)].copy()
        d0["SV_stable"] = (p + "|" + d0.t.dt.round("10ms").astype(str)).map(svmap).fillna(d0.SV_class).to_numpy()
        for k in (3, 4):
            ok = d0[f"FT_seg{k}"].notna() & (d0[f"FT_seg{k}"] > 0) & (d0[f"PT_seg{k}"] > 0)
            d = d0[ok]
            days = np.sort(d.day.unique())
            fid = d.day.map({x: i % 5 for i, x in enumerate(days)}).to_numpy()
            qe = d.Hz.to_numpy() * b["r"] / 1000
            cases = {
                ("운영", "참고 Hz×r"): (d.PT.to_numpy(), qe),
                ("운영", "방법 1′ SV"): (d.PT.to_numpy(), d.SV_stable.to_numpy() / 1000),
                ("운영", "방법 2 FT"): (d.PT.to_numpy(), d.FT.to_numpy() / 1000),
                (f"구간별 {k}틱", "참고 Hz×r"): (d[f"PT_seg{k}"].to_numpy(), qe),
                (f"구간별 {k}틱", "방법 1′ SV"): (d[f"PT_seg{k}"].to_numpy(), d[f"SV_seg{k}"].to_numpy() / 1000),
                (f"구간별 {k}틱", "방법 2 FT"): (d[f"PT_seg{k}"].to_numpy(), d[f"FT_seg{k}"].to_numpy() / 1000),
            }
            for (rule, m), (y, q) in cases.items():
                rows.append({"pump": p, "K": k, "rule": rule, "method": m, "n": len(d), "kept_%": float(ok.mean() * 100),
                             "FT_changed_%": float((d[f"FT_seg{k}"] != d.FT).mean() * 100), **evaluate(d, y, q, fid)})
        print(p, "done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "compare_seg.csv", index=False, encoding="utf-8-sig")

    r3 = R[R.K == 3]
    fig, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
    x = np.arange(len(ev.PUMPS))
    show = [("운영", "방법 1′ SV", "#b9d3f2"), ("구간별 3틱", "방법 1′ SV", "#2a78d6"), ("운영", "방법 2 FT", "#f5c2a5"),
            ("구간별 3틱", "방법 2 FT", "#eb6834")]
    for ax, (mt, title) in zip(axes, [("cv_rmse_inlier_bar", "교차검증 RMSE, 이상치 뺀 사이클 (bar)"),
                                      ("cv_big_err_%", "교차검증 |오차| > 10 bar 사이클 비율 (%)"),
                                      ("daily_hz_range_%p", "하루 안 Hz 단계 사이 편향 (%p)")]):
        for k, (rule, m, col) in enumerate(show):
            v = r3[(r3.rule == rule) & (r3.method == m)].set_index("pump").reindex(ev.PUMPS)[mt]
            ax.bar(x + (k - 1.5) * 0.2, v, 0.19, color=col, label=f"{m} — {rule} 대표값", zorder=2)
        ax.set_title(title, loc="left", fontsize=9.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#ecebe7", lw=0.6)
    axes[0].legend(fontsize=8, frameon=False, ncol=4, loc="upper left")
    axes[-1].set_xticks(x, ev.PUMPS)
    fig.suptitle("대표값 규칙 변경 효과 — 운영(처음 5틱만 뺌) vs 대표 Hz 구간마다 앞 틱 뺌(다시 돌아온 구간 3틱). 학습 09-13 ~ 11-19, 낮을수록 좋음",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(HERE / "17_대표값_개선.png", dpi=100)

    pd.set_option("display.width", 260)
    for k in (3, 4):
        rk = R[R.K == k]
        print(f"\n===== K = {k}  (사이클 유지 비율 %, FT 값이 바뀐 사이클 %)")
        print(rk[(rk.rule == "운영") & (rk.method == "방법 2 FT")].set_index("pump")[["n", "kept_%", "FT_changed_%"]].round(2).reindex(ev.PUMPS).to_string())
        for mt in ["cv_rmse_inlier_bar", "cv_rmse_bar", "cv_big_err_%", "daily_hz_range_%p", "temp_slope_%/C"]:
            print("\n==", mt)
            pv = rk.pivot_table(index="pump", columns=["rule", "method"], values=mt).reindex(ev.PUMPS)
            print(pv.round(3).to_string())


if __name__ == "__main__":
    main()
