"""eval_pressure.py 결과 그림 — leedytest/pressure/*.png

    python model_review_1103/backend/leedytest/pressure/plot_pressure.py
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
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#ecebe7"
OLD, NEW, DATA = "#2a78d6", "#eb6834", "#a3a29d"
R = pd.read_csv(HERE / "eval_all.csv", encoding="utf-8-sig")
NEWF = {p: ("new" if m == "POL" else "new_iso") for p, m in R.groupby("pump").material.first().items()}


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)


def fig_summary():
    mets = [("fit_spread_%", "맞춘 구간 비율 퍼짐 (%)"), ("fit_rmse_bar", "맞춘 구간 RMSE (bar)"),
            ("fit_hz_range_%p", "맞춘 구간 Hz 단계 사이 편향 (%p)"), ("val_spread_%", "맞추지 않은 구간(보정 건강일) 퍼짐 (%)"),
            ("val_hz_range_%p", "맞추지 않은 구간 Hz 단계 사이 편향 (%p)"), ("test_daily_hz_range_%p", "테스트 하루 안 Hz 단계 사이 편향 (%p)"),
            ("fit_temp_slope_%/C", "맞춘 구간 온도 기울기 (%/℃)")]
    fig, axes = plt.subplots(len(mets), 1, figsize=(14, 2.3 * len(mets)), sharex=True)
    x = np.arange(len(ev.PUMPS))
    for ax, (m, title) in zip(axes, mets):
        o = R[(R.form == "old") & (R.Q == "Qe")].set_index("pump").reindex(ev.PUMPS)[m]
        n = pd.Series({p: R[(R.pump == p) & (R.form == NEWF[p]) & (R.Q == "Qe")][m].iloc[0] for p in ev.PUMPS})
        ax.bar(x - 0.2, o, 0.38, color=OLD, label="기존 c0 + R·μQ + K·Q²", zorder=2)
        ax.bar(x + 0.2, n, 0.38, color=NEW, label="새 식 C + BQ + DμQ + AQ² (ISO: D=0)", zorder=2)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        style(ax)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    axes[-1].set_xticks(x, [f"{p}\n{R[R.pump == p].material.iloc[0]}" for p in ev.PUMPS], fontsize=9)
    fig.suptitle("기대 압력 식 비교 — Q = Hz × r (운영과 같은 기대 유량). 막대가 낮을수록 좋다 (온도 기울기는 0에 가까울수록)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(HERE / "01_지표_비교.png", dpi=100)
    plt.close(fig)


def fig_curves(c):
    fig, axes = plt.subplots(4, 4, figsize=(16, 13))
    rows = []
    for ax, p in zip(axes.flat, ev.PUMPS):
        d, b = ev.load_pump(c, p)
        f = d[d.healthy]
        mu = float(f.mu_rel.median())
        lv = f.groupby(f.Hz.round()).agg(n=("PT", "size"), q=("Qe", "median"), pt=("PT", "median"),
                                         lo=("PT", lambda s: s.quantile(0.25)), hi=("PT", lambda s: s.quantile(0.75)))
        lv = lv[lv.n >= 200]
        qmin, qmax = f.Qe.quantile(0.005), f.Qe.quantile(0.995)
        span = qmax - qmin
        grid = np.linspace(max(qmin - 0.5 * span, 0.05), qmax + 0.5 * span, 200)
        inside = (grid >= qmin) & (grid <= qmax)
        for form, col in [("old", OLD), (NEWF[p], NEW)]:
            r = R[(R.pump == p) & (R.form == form) & (R.Q == "Qe")].iloc[0]
            coef = np.array([r[f"coef_{k}"] for k in ev.COEF_NAMES[form]])
            y = ev.FORMS[form][1](grid, np.full_like(grid, mu)) @ coef
            ax.plot(grid[inside], y[inside], color=col, lw=2, zorder=3)
            ax.plot(grid, y, color=col, lw=1, ls="--", zorder=2)
        ax.errorbar(lv.q, lv.pt, yerr=[lv.pt - lv.lo, lv.hi - lv.pt], fmt="o", ms=4, color=DATA, ecolor=DATA, zorder=4)
        ax.axvspan(qmin, qmax, color="#f3f2ee", lw=0, zorder=0)
        ax.set_title(f"{p} ({b['material']}) · Hz 단계 {len(lv)}개 · Q 범위 {qmin:.2f}~{qmax:.2f}", fontsize=9, color=INK)
        ax.set_xlabel("Q = Hz × r (천 단위)", fontsize=8, color=MUTED)
        ax.set_ylabel("PT", fontsize=8, color=MUTED)
        style(ax)
        rows.append({"pump": p, "q_min": round(qmin, 3), "q_max": round(qmax, 3), "q_span_%": round(span / qmin * 100, 1),
                     "n_hz_levels": len(lv)})
    for ax in axes.flat[len(ev.PUMPS):]:
        ax.axis("off")
    axes.flat[-1].plot([], [], color=OLD, lw=2, label="기존 식")
    axes.flat[-1].plot([], [], color=NEW, lw=2, label="새 식 (ISO: D=0)")
    axes.flat[-1].plot([], [], color=MUTED, lw=1, ls="--", label="점선: 관측 Q 범위 밖 (±50%)")
    axes.flat[-1].errorbar([], [], yerr=[], fmt="o", color=DATA, label="건강 사이클 Hz 단계별 PT 중앙값 (25~75%)")
    axes.flat[-1].legend(loc="center", fontsize=10, frameon=False)
    fig.suptitle("기대 압력 곡선 — 탱크 온도 중앙값의 μ 에서. 회색 띠 = 맞춘 데이터의 Q 범위", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(HERE / "02_압력곡선.png", dpi=95)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(HERE / "q_range.csv", index=False, encoding="utf-8-sig")


def fig_hz_bias():
    h = pd.read_csv(HERE / "hz_level_bias.csv", encoding="utf-8-sig")
    h = h[h.Q == "Qe"]
    fig, axes = plt.subplots(4, 4, figsize=(16, 11))
    for ax, p in zip(axes.flat, ev.PUMPS):
        for form, col, dx in [("old", OLD, -0.15), (NEWF[p], NEW, 0.15)]:
            g = h[(h.pump == p) & (h.form == form)].sort_values("Hz")
            ax.scatter(np.arange(len(g)) + dx, (g.ratio_med - 1) * 100, s=36, color=col, zorder=3)
            ax.set_xticks(np.arange(len(g)), [str(int(v)) for v in g.Hz], fontsize=7, rotation=90)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(p, fontsize=10, color=INK)
        ax.set_ylabel("비율 중앙값 - 1 (%)", fontsize=8, color=MUTED)
        style(ax)
    for ax in axes.flat[len(ev.PUMPS):]:
        ax.axis("off")
    axes.flat[-1].scatter([], [], color=OLD, label="기존 식")
    axes.flat[-1].scatter([], [], color=NEW, label="새 식 (ISO: D=0)")
    axes.flat[-1].legend(loc="center", fontsize=10, frameon=False)
    fig.suptitle("Hz 단계별 편향 — 맞춘 구간 건강 사이클, 단계별 실측/기대 비율 중앙값 (200사이클 이상 단계). 0에 모일수록 좋다",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "03_Hz단계_편향.png", dpi=95)
    plt.close(fig)


def fig_temp():
    fig, axes = plt.subplots(4, 4, figsize=(16, 11))
    for ax, p in zip(axes.flat, ev.PUMPS):
        d = pd.read_pickle(ev.LEEDY / "data" / "pressure" / f"ratio_{p}.pkl")
        f = d[d.healthy]
        tb = (f.T_C * 2).round() / 2
        for form, col in [("old", OLD), (NEWF[p], NEW)]:
            g = ((f[f"r_{form}_Qe"] - 1) * 100).groupby(tb).agg(["median", "size"])
            g = g[g["size"] >= 100]
            ax.plot(g.index, g["median"], color=col, lw=2, marker="o", ms=4)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(f"{p}", fontsize=10, color=INK)
        ax.set_xlabel("탱크 온도 (℃, 0.5℃ 구간)", fontsize=8, color=MUTED)
        ax.set_ylabel("비율 - 1 (%)", fontsize=8, color=MUTED)
        style(ax)
    for ax in axes.flat[len(ev.PUMPS):]:
        ax.axis("off")
    axes.flat[-1].plot([], [], color=OLD, lw=2, label="기존 식")
    axes.flat[-1].plot([], [], color=NEW, lw=2, label="새 식 (ISO: D=0)")
    axes.flat[-1].legend(loc="center", fontsize=10, frameon=False)
    fig.suptitle("온도별 편향 — 맞춘 구간 건강 사이클, 0.5℃ 구간 비율 중앙값 (100사이클 이상). 평평할수록 점도 보정이 맞다",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "04_온도_편향.png", dpi=95)
    plt.close(fig)


def fig_daily():
    fig, axes = plt.subplots(7, 2, figsize=(16, 17), sharex=True)
    for ax, p in zip(axes.T.flat, ev.PUMPS):
        d = pd.read_pickle(ev.LEEDY / "data" / "pressure" / f"ratio_{p}.pkl")
        dd = (d.t - pd.Timedelta(hours=6)).dt.normalize()
        for form, col in [("old", OLD), (NEWF[p], NEW)]:
            g = ((d[f"r_{form}_Qe"] - 1) * 100).groupby(dd).median()
            ax.plot(g.index + pd.Timedelta(hours=15), g.values, color=col, lw=1.6, marker="o", ms=2)
        ax.axvspan(pd.Timestamp("2026-09-14"), ev.TEST_START, color="#f3f2ee", lw=0, zorder=0)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_ylabel(f"{p}\n비율 - 1 (%)", fontsize=8, color=MUTED)
        style(ax)
    axes[0, 0].plot([], [], color=OLD, label="기존 식 (= 지금 r_phys 를 다시 맞춘 것)")
    axes[0, 0].plot([], [], color=NEW, label="새 식 (ISO: D=0)")
    axes[0, 0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("일별 실측/기대 비율 중앙값 — 회색 띠 = 맞춘 구간(~10-04), 이후 테스트. 두 식이 같은 변화를 보이는지",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(HERE / "05_일별_비율.png", dpi=95)
    plt.close(fig)


if __name__ == "__main__":
    c = pd.read_pickle(ev.SRC)
    fig_summary()
    fig_curves(c)
    fig_hz_bias()
    fig_temp()
    fig_daily()
    print(pd.read_csv(HERE / "q_range.csv").to_string(index=False))
