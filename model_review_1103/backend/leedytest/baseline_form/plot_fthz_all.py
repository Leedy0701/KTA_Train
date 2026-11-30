"""14대 FT/Hz 사이클 값 — train · val · test 전 기간 한 그림.

    python model_review_1103/backend/leedytest/baseline_form/plot_fthz_all.py

사이클 집합은 forms.fit_sets 와 같다 (주된 안정 출처, 알람·정지 제외, 09-27·P7 유량계 이벤트 제외).
구간은 make_baselines: train ~09-27, val 09-28 ~ 10-04, test 10-05 ~ (기준선은 train+val 로 맞춤).
출력 05_FTHz_전체기간.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402

import forms as F  # noqa: E402
from eval_physics import style, INK, MUTED  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
SPLITS = [("train", "train (~09-27)", "#2a78d6"), ("val", "val (09-28~10-04)", "#1baf7a"),
          ("test", "test (10-05~11-26)", "#eb6834")]

fig, axes = plt.subplots(2, 7, figsize=(24, 8), sharex=True)
for ax, p in zip(axes.T.flat, F.ORDER):
    c = F.fit_sets(p)[0]
    c = c[~c.excluded]
    for sp, lab, col in SPLITS:
        d = c[c.split == sp]
        ax.scatter(d.t_start, d.FT_Hz, s=2, color=col, alpha=0.25, lw=0, rasterized=True, label=lab)
    lo, hi = c.FT_Hz.quantile([0.002, 0.998])
    pad = (hi - lo) * 0.08
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_title(f"{p}  (n={len(c):,})", fontsize=10, color=INK, loc="left")
    style(ax)
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
for ax in axes[:, 0]:
    ax.set_ylabel("FT/Hz (사이클)", fontsize=9, color=MUTED)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=3, frameon=False, fontsize=10, markerscale=6,
           scatterpoints=1, handletextpad=0.3)
for lh in fig.legends[0].legend_handles:
    lh.set_alpha(1)
fig.suptitle("FT/Hz 사이클 값 — 09-10 ~ 11-26, 위 POL · 아래 ISO (y축은 펌프마다 0.2~99.8% 범위)",
             x=0.01, ha="left", fontsize=12, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(F.HERE / "05_FTHz_전체기간.png", dpi=110)
print("저장", F.HERE / "05_FTHz_전체기간.png")
