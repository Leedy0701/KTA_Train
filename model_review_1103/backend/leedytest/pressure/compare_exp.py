"""기대 압력 PT = A·Q² + B·μ(T)·Q + C + D·e^(E·Hz) — 기존 2차식(compare_refit.py)과 같은 학습 데이터·같은 평가로 비교.

    python model_review_1103/backend/leedytest/pressure/compare_exp.py

맞추기: E 를 정하면 나머지는 선형 → E 마다 _robust_lstsq 로 A·B·C·D 를 맞추고, 남긴 사이클의 RMSE 가 가장 작은 E 를 찾는다
       (격자 E = −8 ~ 8 [1/kHz] → 가장 좋은 점 주변을 다시 촘촘히). 수치 안정을 위해 지수는 e^(E·(h − h0)), h = Hz/1000,
       h0 = 학습 사이클 Hz 중앙값/1000 — D·e^(E·Hz) 와 같은 식이고 D 크기만 다르다 (D_원래 = D' · e^(−E·h0)).
Q: "Qm" 실측 FT, "Qe" Hz × r. 단위 q = Q/1000.
학습·평가: compare_refit.py 와 같다 (운영 기준선 건강일, 일 단위 5겹 교차검증, 테스트 10-05 ~).
출력: compare_exp.csv, 08_지수항_비교.png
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
from compare_refit import stats  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
GRID = np.r_[np.linspace(-8, -0.05, 60), np.linspace(0.05, 8, 60)]


def design(d, q, E, h0):
    qq, mu, h = d[q].to_numpy(), d.mu_rel.to_numpy(), d.Hz.to_numpy() / 1000.0
    return np.c_[qq ** 2, mu * qq, np.ones_like(qq), np.exp(E * (h - h0))]


def fit_exp(f, q):
    h0 = float(np.median(f.Hz)) / 1000.0
    y = f.PT.to_numpy()

    def obj(E):
        X = design(f, q, E, h0)
        c, keep = ev.robust_lstsq(X, y)
        return float(np.sqrt(np.mean((y[keep] - X[keep] @ c) ** 2))), c

    best = min(GRID, key=lambda E: obj(E)[0])
    fine = np.linspace(best - 0.15, best + 0.15, 31)
    E = min(fine, key=lambda e: obj(e)[0]) if abs(best) > 0.04 else best
    c = obj(E)[1]
    return E, c, h0


def predict(d, q, E, c, h0):
    return design(d, q, E, h0) @ c


def cv_exp(f, q, k=5):
    days = np.sort(f.day.unique())
    fid = f.day.map({d: i % k for i, d in enumerate(days)}).to_numpy()
    exp = np.full(len(f), np.nan)
    for i in range(k):
        tr = fid != i
        E, c, h0 = fit_exp(f[tr], q)
        exp[~tr] = predict(f[~tr], q, E, c, h0)
    return exp


def main():
    c = pd.concat([pd.read_pickle(ev.SRC), pd.read_pickle(ev.LEEDY / "data" / "pressure" / "cycles_early.pkl")],
                  ignore_index=True).drop_duplicates(subset=["pump", "t_start"])
    rows = []
    for p in ev.PUMPS:
        d, b = ev.load_pump(c, p)
        f, te = d[d.healthy], d[d.split == "test"]
        for q in ("Qm", "Qe"):
            E, coef, h0 = fit_exp(f, q)
            ef = predict(f, q, E, coef, h0)
            r = {"pump": p, "material": b["material"], "Q": q, "form": "exp",
                 "A": coef[0], "B": coef[1], "C": coef[2], "D_scaled": coef[3], "E_per_kHz": E, "h0_kHz": h0,
                 "D_orig": coef[3] * np.exp(-E * h0),
                 "exp_term_range_bar": float(np.ptp(coef[3] * np.exp(E * (f.Hz.to_numpy() / 1000 - h0))))}
            r.update(stats(f, f.PT.to_numpy(), ef, "fit"))
            r["fit_temp_slope_%/C"] = ev.temp_slope(f, f.PT.to_numpy() / ef)
            r.update(stats(f, f.PT.to_numpy(), cv_exp(f, q), "cv"))
            et = predict(te, q, E, coef, h0)
            r.update(stats(te, te.PT.to_numpy(), et, "test", hz=False))
            r["test_daily_hz_range_%p"], _ = ev.daily_hz_range(te, te.PT.to_numpy() / et)
            rows.append(r)
            print(p, q, f"E={E:+.2f}/kHz  cv_rmse={r['cv_rmse_bar']:.3f}", flush=True)
    X = pd.DataFrame(rows)
    old = pd.read_csv(HERE / "compare_refit.csv", encoding="utf-8-sig").assign(form="quad")
    A = pd.concat([old, X], ignore_index=True)
    A.to_csv(HERE / "compare_exp.csv", index=False, encoding="utf-8-sig")

    lab = {("quad", "Qe"): "2차식 Q = Hz×r", ("quad", "Qm"): "2차식 Q = 실측 FT",
           ("exp", "Qm"): "지수항 식 Q = 실측 FT", ("exp", "Qe"): "지수항 식 Q = Hz×r"}
    col = {("quad", "Qe"): "#2a78d6", ("quad", "Qm"): "#eb6834", ("exp", "Qm"): "#1baf7a", ("exp", "Qe"): "#6250d6"}
    mets = [("cv_rmse_bar", "교차검증 RMSE — 맞추지 않은 날 (bar)"), ("cv_spread_%", "교차검증 비율 퍼짐 (%)"),
            ("cv_hz_range_%p", "교차검증 Hz 단계 사이 편향 (%p)"), ("test_daily_hz_range_%p", "테스트 하루 안 Hz 단계 사이 편향 (%p)")]
    fig, axes = plt.subplots(len(mets), 1, figsize=(15, 2.7 * len(mets)), sharex=True)
    x = np.arange(len(ev.PUMPS))
    for ax, (m, title) in zip(axes, mets):
        for k, key in enumerate(lab):
            v = A[(A.form == key[0]) & (A.Q == key[1])].set_index("pump").reindex(ev.PUMPS)[m]
            ax.bar(x + (k - 1.5) * 0.2, v, 0.19, color=col[key], label=lab[key], zorder=2)
        ax.set_title(title, loc="left", fontsize=9.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#ecebe7", lw=0.6)
    axes[0].legend(fontsize=8, frameon=False, ncol=4, loc="upper left")
    axes[-1].set_xticks(x, [f"{p}\n{A[A.pump == p].material.iloc[0]}" for p in ev.PUMPS], fontsize=9)
    fig.suptitle("기대 압력 — 2차식 vs A·Q² + B·μ·Q + C + D·e^(E·Hz) (같은 학습 데이터, 막대 낮을수록 좋음)", x=0.01, ha="left",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "08_지수항_비교.png", dpi=100)

    pd.set_option("display.width", 260)
    cols = ["pump", "form", "Q", "cv_rmse_bar", "cv_spread_%", "cv_hz_range_%p", "test_daily_hz_range_%p", "fit_temp_slope_%/C"]
    print(A.sort_values(["pump", "form", "Q"])[cols].round(3).to_string(index=False))
    print(X[["pump", "Q", "A", "B", "C", "D_scaled", "E_per_kHz", "exp_term_range_bar"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
