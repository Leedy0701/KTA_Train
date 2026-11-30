"""14대 FT/Hz ~ 탱크 온도 산포도 — train · val · test.

    python model_review_1103/backend/leedytest/baseline_form/plot_fthz_temp.py

사이클 집합은 forms.fit_sets 와 같다 (주된 안정 출처, 알람·정지 제외, 09-27·P7 유량계 이벤트 제외).
온도 = 사이클 T_C (원료 탱크 온도, 사이클 켜진 동안 중앙값).
출력 06_FTHz_온도.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import forms as F  # noqa: E402
from eval_physics import style, INK, MUTED  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
SPLITS = [("train", "train (~09-27)", "#2a78d6"), ("val", "val (09-28~10-04)", "#1baf7a"),
          ("test", "test (10-05~11-26)", "#eb6834")]

fig, axes = plt.subplots(2, 7, figsize=(24, 8))
for ax, p in zip(axes.T.flat, F.ORDER):
    c = F.fit_sets(p)[0]
    c = c[~c.excluded]
    for sp, lab, col in SPLITS[::-1]:          # test 를 먼저 깔고 train·val 을 위에
        d = c[c.split == sp]
        ax.scatter(d.T_C, d.FT_Hz, s=2, color=col, alpha=0.2, lw=0, rasterized=True, label=lab)
    for col_, q in (("FT_Hz", (0.002, 0.998)), ("T_C", (0.001, 0.999))):
        lo, hi = c[col_].quantile(list(q))
        pad = (hi - lo) * 0.08
        (ax.set_ylim if col_ == "FT_Hz" else ax.set_xlim)(lo - pad, hi + pad)
    ax.set_title(f"{p}  (탱크 {F.json.load(open(F.BASE_DIR.parent / 'pump_settings.json', encoding='utf-8'))['pumps'][p]['tank']})",
                 fontsize=10, color=INK, loc="left")
    style(ax)
for ax in axes[-1]:
    ax.set_xlabel("탱크 온도 (℃)", fontsize=9, color=MUTED)
for ax in axes[:, 0]:
    ax.set_ylabel("FT/Hz (사이클)", fontsize=9, color=MUTED)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="upper right", ncol=3, frameon=False, fontsize=10, markerscale=6)
for lh in fig.legends[0].legend_handles:
    lh.set_alpha(1)
fig.suptitle("FT/Hz ~ 탱크 온도 — 09-10 ~ 11-26, 위 POL · 아래 ISO (축은 펌프마다 0.2~99.8% 범위)",
             x=0.01, ha="left", fontsize=12, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(F.HERE / "06_FTHz_온도.png", dpi=110)
print("저장", F.HERE / "06_FTHz_온도.png")
