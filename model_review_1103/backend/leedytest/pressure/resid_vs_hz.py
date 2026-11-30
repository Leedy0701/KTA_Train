"""오차항 모양 보기 — 실측 Q(FT)로 맞춘 기존 2차식 PT = A·Q² + B·μ·Q + C 의 잔차(실측 PT - 식)를 Hz 에 대해 전 사이클 산포.

    python model_review_1103/backend/leedytest/pressure/resid_vs_hz.py

계수: compare_refit.csv 의 Q = Qm (실측 FT) 2차식 — 운영 기준선과 같은 학습 데이터(건강 사이클)로 맞춘 것. q = FT/1000.
사이클: data/pressure/cycles.pkl + cycles_early.pkl (09-10 ~ 11-19). 판정에서 빠지는 사이클(flag_any: 알람·정지·수집 간격)만 뺀 전부.
  색: 학습 건강 사이클 / 10-05 전 나머지 / 테스트(10-05 ~) / 다른 안정 출처(식을 맞출 때 안 쓴 clean·shot 쪽, 회색)
선: 학습 건강 사이클의 Hz 단계별 중앙값(200 사이클 이상 단계).
출력: 09_잔차_Hz_산포.png, resid_by_hz.csv (펌프 × 구분 × Hz 단계별 잔차 중앙값·사분위·개수)
"""
import ast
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
CAT = [("다른 안정 출처", "#c3c2b7"), ("테스트 10-05~", "#eb6834"), ("10-05 전 나머지", "#1baf7a"), ("학습 건강 사이클", "#2a78d6")]


def main():
    c = pd.concat([pd.read_pickle(ev.SRC), pd.read_pickle(ev.LEEDY / "data" / "pressure" / "cycles_early.pkl")],
                  ignore_index=True).drop_duplicates(subset=["pump", "t_start"])
    co = pd.read_csv(HERE / "compare_refit.csv", encoding="utf-8-sig")
    co = co[co.Q == "Qm"].set_index("pump").coef.map(ast.literal_eval)
    fig, axes = plt.subplots(4, 4, figsize=(20, 17))
    rows = []
    for ax, p in zip(axes.flat, ev.PUMPS):
        dm, b = ev.load_pump(c, p)                                   # 주된 안정 출처 (건강·구간 표시 포함)
        healthy = set(dm.loc[dm.healthy, "t_start"])
        a = c[(c.pump == p) & ~c.flag_any.astype(bool)].dropna(subset=["FT", "PT", "Hz", "mu_rel"])
        a = a[(a.FT > 0) & (a.Hz > 0)].copy()
        a["t"] = pd.to_datetime(a.t_start)
        c0, c1, c2 = co[p]                                           # PT = c0 + c1·μ·q + c2·q²
        q = a.FT.to_numpy() / 1000
        a["resid"] = a.PT.to_numpy() - (c0 + c1 * a.mu_rel.to_numpy() * q + c2 * q * q)
        main_src = b["fitted_on"]["steady_src"]
        a["cat"] = np.select([a.steady_src != main_src, a.t >= ev.TEST_START, a.t_start.isin(healthy)],
                             ["다른 안정 출처", "테스트 10-05~", "학습 건강 사이클"], "10-05 전 나머지")
        lo, hi = a.resid.quantile([0.001, 0.999])
        pad = (hi - lo) * 0.1
        for name, col in CAT:
            x = a[a.cat == name]
            ax.scatter(x.Hz, x.resid.clip(lo - pad, hi + pad), s=1.2, color=col, alpha=0.25 if name != "학습 건강 사이클" else 0.35,
                       lw=0, rasterized=True)
        h = a[a.cat == "학습 건강 사이클"]
        g = h.groupby(h.Hz.round()).resid.agg(["median", "size"])
        g = g[g["size"] >= 200]
        ax.plot(g.index, g["median"], color="#0b0b0b", lw=1.2, marker="o", ms=3, zorder=5)
        ax.axhline(0, color="#52514e", lw=0.6)
        ax.set_ylim(lo - pad, hi + pad)
        n_out = int(((a.resid < lo - pad) | (a.resid > hi + pad)).sum())
        ax.set_title(f"{p} ({b['material']}, 식 출처 {main_src}) · {len(a):,} 사이클" + (f" · 범위 밖 {n_out}개 가장자리에" if n_out else ""),
                     fontsize=9, loc="left")
        ax.set_xlabel("Hz 지령", fontsize=8, color="#52514e")
        ax.set_ylabel("실측 PT - 2차식 (bar)", fontsize=8, color="#52514e")
        ax.tick_params(labelsize=7.5, colors="#52514e")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for (cat, hz), s in a.groupby(["cat", a.Hz.round()]).resid:
            rows.append({"pump": p, "구분": cat, "Hz": int(hz), "n": len(s), "median": round(s.median(), 3),
                         "q25": round(s.quantile(0.25), 3), "q75": round(s.quantile(0.75), 3)})
    for ax in axes.flat[len(ev.PUMPS):]:
        ax.axis("off")
    leg = axes.flat[-1]
    for name, col in reversed(CAT):
        leg.scatter([], [], s=40, color=col, label=name)
    leg.plot([], [], color="#0b0b0b", marker="o", label="학습 건강 사이클 Hz 단계별 중앙값")
    leg.legend(loc="center", fontsize=11, frameon=False)
    fig.suptitle("실측 FT 로 맞춘 2차식 PT = A·Q² + B·μ·Q + C 의 잔차 (실측 PT - 식) 대 Hz — 판정에서 빠지는 사이클만 빼고 전부",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(HERE / "09_잔차_Hz_산포.png", dpi=90)
    pd.DataFrame(rows).to_csv(HERE / "resid_by_hz.csv", index=False, encoding="utf-8-sig")
    print("saved")


if __name__ == "__main__":
    main()
