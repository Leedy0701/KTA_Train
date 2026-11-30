"""기대 압력 PT = c0 + R·μ·Q + K·Q² — Q = 기대 유량(Hz × r) vs Q = 실측 유량(FT), 둘 다 같은 학습 데이터로 다시 맞춰 비교.

    python model_review_1103/backend/leedytest/pressure/compare_refit.py

학습: 운영 기준선과 같은 규칙·같은 구간 — 10-05 전, 기준선 JSON pt_fit 건강일 ∩ 건강 시간(K ±5%), 주된 안정 출처,
      알람·정지·수집 간격 제외, 09-27·P7 유량계 구간 제외. 09-10 ~ 09-14 07:00 은 build_early.py 로 채웠다.
      방법도 같다 (_robust_lstsq). 확인: Q = Hz × r 로 다시 맞춘 계수가 운영 pt_coef 와 같은지.
평가: ① 학습 데이터에 맞춘 오차 ② 학습 구간 안 일 단위 5겹 교차검증(맞추지 않은 날 예측) ③ 테스트 10-05 ~
출력: compare_refit.csv, 07_재맞춤_비교.png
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

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
KO = {"Qe": "Q = Hz × r (기대 유량)", "Qm": "Q = 실측 FT"}
COL = {"Qe": "#2a78d6", "Qm": "#eb6834"}


def X(d, q):
    qq = d[q].to_numpy()
    return np.c_[np.ones_like(qq), d.mu_rel.to_numpy() * qq, qq ** 2]


def stats(d, pt, exp, prefix, hz=True):
    ratio = pt / exp
    res = pt - exp
    o = {f"{prefix}_n": len(pt), f"{prefix}_rmse_bar": float(np.sqrt(np.mean(res ** 2))),
         f"{prefix}_bias_%": float((np.median(ratio) - 1) * 100), f"{prefix}_spread_%": ev.spread(ratio) * 100}
    if hz:
        o[f"{prefix}_hz_range_%p"], _ = ev.hz_level_range(d, ratio, 200)
    return o


def cv_by_day(f, q, k=5):
    """건강일을 날짜순으로 k 묶음에 돌려 담아, 한 묶음씩 빼고 맞춘 뒤 뺀 날을 예측."""
    days = np.sort(f.day.unique())
    fold = {d: i % k for i, d in enumerate(days)}
    fid = f.day.map(fold).to_numpy()
    exp = np.full(len(f), np.nan)
    for i in range(k):
        tr = fid != i
        c, _ = ev.robust_lstsq(X(f[tr], q), f.PT.to_numpy()[tr])
        exp[~tr] = X(f[~tr], q) @ c
    return exp


def main():
    c = pd.concat([pd.read_pickle(ev.SRC), pd.read_pickle(ev.LEEDY / "data" / "pressure" / "cycles_early.pkl")],
                  ignore_index=True).drop_duplicates(subset=["pump", "t_start"])
    rows = []
    for p in ev.PUMPS:
        d, b = ev.load_pump(c, p)
        f, te = d[d.healthy], d[d.split == "test"]
        base = {"pump": p, "material": b["material"], "n_healthy_days": int(f.day.nunique()),
                "n_healthy_json_days": len(b["fitted_on"]["pt_fit"]["healthy_days"]),
                "n_fit": len(f), "n_fit_json": b["fitted_on"]["pt_fit"]["n"]}
        for q in ("Qe", "Qm"):
            coef, keep = ev.robust_lstsq(X(f, q), f.PT.to_numpy())
            r = {**base, "Q": q, "coef": [round(float(x), 6) for x in coef], "n_outliers": int((~keep).sum())}
            if q == "Qe":   # 운영 계수 재현 확인 (운영은 FT_e 원단위, 여기는 q = Q/1000)
                oc = b["pt_coef"]
                r["ops_coef_scaled"] = [round(oc[0], 6), round(oc[1] * 1000, 6), round(oc[2] * 1e6, 6)]
            r.update(stats(f, f.PT.to_numpy(), X(f, q) @ coef, "fit"))
            r["fit_temp_slope_%/C"] = ev.temp_slope(f, f.PT.to_numpy() / (X(f, q) @ coef))
            r.update(stats(f, f.PT.to_numpy(), cv_by_day(f, q), "cv"))
            et = X(te, q) @ coef
            r.update(stats(te, te.PT.to_numpy(), et, "test", hz=False))
            r["test_daily_hz_range_%p"], r["test_days"] = ev.daily_hz_range(te, te.PT.to_numpy() / et)
            rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "compare_refit.csv", index=False, encoding="utf-8-sig")

    mets = [("fit_rmse_bar", "학습 데이터 RMSE (bar)"), ("cv_rmse_bar", "교차검증 RMSE — 맞추지 않은 날 (bar)"),
            ("cv_hz_range_%p", "교차검증 Hz 단계 사이 편향 (%p)"), ("test_daily_hz_range_%p", "테스트 하루 안 Hz 단계 사이 편향 (%p)")]
    fig, axes = plt.subplots(len(mets), 1, figsize=(14, 2.6 * len(mets)), sharex=True)
    x = np.arange(len(ev.PUMPS))
    for ax, (m, title) in zip(axes, mets):
        for k, q in enumerate(("Qe", "Qm")):
            v = R[R.Q == q].set_index("pump").reindex(ev.PUMPS)[m]
            ax.bar(x + (k - 0.5) * 0.38, v, 0.36, color=COL[q], label=KO[q], zorder=2)
        ax.set_title(title, loc="left", fontsize=9.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#ecebe7", lw=0.6)
    axes[0].legend(fontsize=8, frameon=False, ncol=2, loc="upper left")
    axes[-1].set_xticks(x, [f"{p}\n{R[R.pump == p].material.iloc[0]}" for p in ev.PUMPS], fontsize=9)
    fig.suptitle("기대 압력 2차식 — 같은 학습 데이터로 다시 맞춘 두 식 (막대 낮을수록 좋음)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "07_재맞춤_비교.png", dpi=100)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_colwidth", 60)
    print(R[R.Q == "Qe"][["pump", "n_healthy_days", "n_healthy_json_days", "n_fit", "n_fit_json", "coef", "ops_coef_scaled"]].to_string(index=False))
    cols = ["pump", "Q", "fit_rmse_bar", "fit_spread_%", "fit_hz_range_%p", "fit_temp_slope_%/C", "cv_rmse_bar", "cv_spread_%",
            "cv_hz_range_%p", "test_rmse_bar", "test_spread_%", "test_daily_hz_range_%p"]
    print(R[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
