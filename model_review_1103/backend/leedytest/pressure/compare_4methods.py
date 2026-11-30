"""압력을 유량·온도의 함수로 — 네 방법 비교.

    python model_review_1103/backend/leedytest/pressure/compare_4methods.py

방법 1  P = A·Q² + B·μ(T)·Q + C              Q = SV  (사이클 대표 목표 유량 SV_class = 켜진 틱 최빈값)
방법 2  같은 식                              Q = FT  (안정 구간 중앙값 — 운영 대표값)
방법 3  P = A·Q² + B·Q + C + D·μ(T)·Q          Q = SV
방법 4  같은 식                              Q = FT
참고    방법 1 식, Q = Hz × r (지금 운영 기대 압력)

대표값: 운영 전처리(PumpProcessor.cycle_features)가 낸 사이클 값 그대로 — P = 안정 구간 PT 중앙값(사출 영향 틱 제외),
        FT = 같은 틱 FT 중앙값, SV = SV_class, μ = 탱크 온도 중앙값의 상대 점도. 입력 data/pressure/cycles.pkl + cycles_early.pkl.
계수 학습: 운영 기준선과 같은 데이터·같은 방법 — 10-05 전 건강 사이클(기준선 JSON 건강일 ∩ 건강 시간, 주된 안정 출처,
        알람·정지 제외), _robust_lstsq(최소제곱 → 상대잔차 5·MAD 밖 제거 → 다시). q = Q/1000.
평가: 학습 데이터 오차, 일 단위 5겹 교차검증(접힘마다 다시 학습), 테스트 10-05 ~ (실제 상태 변화가 섞임).
출력: compare_4methods.csv, 12_4방법_비교.png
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
METHODS = {  # 이름: (식, Q 열, 계수 이름)
    "ref": ("2", "Qe", ["C", "B", "A"]),
    "m1": ("2", "Qs", ["C", "B", "A"]),
    "m2": ("2", "Qm", ["C", "B", "A"]),
    "m3": ("4", "Qs", ["C", "B", "D", "A"]),
    "m4": ("4", "Qm", ["C", "B", "D", "A"]),
}
KO = {"ref": "참고: 운영 (Q=Hz×r)", "m1": "방법 1 (Q=SV)", "m2": "방법 2 (Q=FT)", "m3": "방법 3 (Q=SV, +B·Q)",
      "m4": "방법 4 (Q=FT, +B·Q)"}
COL = {"ref": "#a3a29d", "m1": "#2a78d6", "m2": "#eb6834", "m3": "#1baf7a", "m4": "#6250d6"}


def X(d, m):
    form, q, _ = METHODS[m]
    qq, mu = d[q].to_numpy(), d.mu_rel.to_numpy()
    one = np.ones_like(qq)
    return np.c_[one, mu * qq, qq ** 2] if form == "2" else np.c_[one, qq, mu * qq, qq ** 2]


def stats(d, pt, exp, prefix, hz=True):
    ratio = pt / exp
    o = {f"{prefix}_rmse_bar": float(np.sqrt(np.mean((pt - exp) ** 2))), f"{prefix}_bias_%": float((np.median(ratio) - 1) * 100),
         f"{prefix}_spread_%": ev.spread(ratio) * 100}
    if hz:
        o[f"{prefix}_hz_range_%p"], _ = ev.hz_level_range(d, ratio, 200)
    return o


def main():
    c = pd.concat([pd.read_pickle(ev.SRC), pd.read_pickle(ev.LEEDY / "data" / "pressure" / "cycles_early.pkl")],
                  ignore_index=True).drop_duplicates(subset=["pump", "t_start"])
    rows = []
    for p in ev.PUMPS:
        d, b = ev.load_pump(c, p)
        d = d[d.SV_class > 0].copy()
        d["Qs"] = d.SV_class / 1000.0
        f, te = d[d.healthy], d[d.split == "test"]
        days = np.sort(f.day.unique())
        fid = f.day.map({x: i % 5 for i, x in enumerate(days)}).to_numpy()
        y = f.PT.to_numpy()
        for m in METHODS:
            Xf = X(f, m)
            coef, keep = ev.robust_lstsq(Xf, y)
            ef = Xf @ coef
            r = {"pump": p, "material": b["material"], "method": m, "n_fit": len(f), "n_days": len(days),
                 **{f"coef_{k}": v for k, v in zip(METHODS[m][2], coef)}, "n_outliers": int((~keep).sum())}
            cols = Xf[:, 1:] / np.linalg.norm(Xf[:, 1:], axis=0)
            r["cond"] = float(np.linalg.cond(np.c_[Xf[:, :1] / np.linalg.norm(Xf[:, :1]), cols]))
            r.update(stats(f, y, ef, "fit"))
            r["fit_temp_slope_%/C"] = ev.temp_slope(f, y / ef)
            cv = np.full(len(f), np.nan)
            for i in range(5):
                tr = fid != i
                cc, _ = ev.robust_lstsq(Xf[tr], y[tr])
                cv[~tr] = Xf[~tr] @ cc
            r.update(stats(f, y, cv, "cv"))
            et = X(te, m) @ coef
            r.update(stats(te, te.PT.to_numpy(), et, "test", hz=False))
            r["test_daily_hz_range_%p"], _ = ev.daily_hz_range(te, te.PT.to_numpy() / et)
            rows.append(r)
        print(p, "done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "compare_4methods.csv", index=False, encoding="utf-8-sig")

    mets = [("cv_rmse_bar", "교차검증 RMSE — 학습에 안 쓴 날 (bar)"), ("cv_spread_%", "교차검증 비율 퍼짐 (%)"),
            ("cv_hz_range_%p", "교차검증 Hz 단계 사이 편향 (%p)"), ("test_daily_hz_range_%p", "테스트 하루 안 Hz 단계 사이 편향 (%p)"),
            ("fit_temp_slope_%/C", "학습 데이터 온도 기울기 (%/℃, 0 이 좋음)")]
    fig, axes = plt.subplots(len(mets), 1, figsize=(15, 2.6 * len(mets)), sharex=True)
    x = np.arange(len(ev.PUMPS))
    for ax, (mt, title) in zip(axes, mets):
        for k, m in enumerate(METHODS):
            v = R[R.method == m].set_index("pump").reindex(ev.PUMPS)[mt]
            ax.bar(x + (k - 2) * 0.17, v, 0.16, color=COL[m], label=KO[m], zorder=2)
        ax.axhline(0, color="#52514e", lw=0.6)
        ax.set_title(title, loc="left", fontsize=9.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#ecebe7", lw=0.6)
    axes[0].legend(fontsize=8, frameon=False, ncol=5, loc="upper left")
    axes[-1].set_xticks(x, [f"{p}\n{R[R.pump == p].material.iloc[0]}" for p in ev.PUMPS], fontsize=9)
    fig.suptitle("압력 = f(유량, 온도) 네 방법 — 운영 대표값, 운영 기준선과 같은 학습 데이터 (막대 낮을수록 좋음)", x=0.01, ha="left",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "12_4방법_비교.png", dpi=100)

    pd.set_option("display.width", 260)
    for mt in ["fit_rmse_bar", "cv_rmse_bar", "cv_spread_%", "cv_hz_range_%p", "test_daily_hz_range_%p", "test_rmse_bar",
               "fit_temp_slope_%/C", "cond"]:
        print("\n==", mt)
        print(R.pivot(index="pump", columns="method", values=mt).reindex(ev.PUMPS)[list(METHODS)].round(3).to_string())
    print(R[R.method.isin(["m1", "m3", "m4"])][["pump", "method", "coef_C", "coef_B", "coef_D", "coef_A"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
