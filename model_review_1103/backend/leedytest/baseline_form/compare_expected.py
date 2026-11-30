"""운영 기준선 기대 FT/Hz vs 실제 FT/Hz — 14대, 09-10 ~ 11-26.

    python model_review_1103/backend/leedytest/baseline_form/compare_expected.py

기대값은 운영 기준선 JSON(backend/models/pump_cycle/baseline/{pump}.json) 계수를
PumpBaseline.expected_fthz 식 그대로 넣어 계산한다 (다시 맞추지 않음).
    POL : a + b·h + c·h² + d·(μ−1),  h = Hz/1000
    ISO : a + b·(PT/Hz×1000)/μ
사이클 : 펌프 주된 안정 출처, 알람·정지 제외, 09-27·P7 유량계 이벤트 제외 (forms.fit_sets 와 같은 집합)
구간   : fit = ~10-04 (기준선을 맞춘 구간), post = 10-05 ~ 11-26

출력
- expected_vs_actual.csv        펌프 × 구간: 실제·기대 중앙값, 잔차 중앙값·퍼짐, Hz 단계 편향
- expected_vs_actual_levels.csv 펌프 × 구간 × Hz 단계: 실제·기대 중앙값, 잔차 중앙값
- expected_vs_actual_daily.csv  펌프 × 날: 실제·기대 중앙값
- 03_FTHz_Hz단계_실제vs기대.png, 04_FTHz_날별_실제vs기대.png
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import forms as F  # noqa: E402
from eval_physics import op_day, spread, style, INK, MUTED  # noqa: E402

HERE = F.HERE
LEVEL_MIN = 100
C_ACT, C_EXP = "#2a78d6", "#eb6834"
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def expected_fthz(b, d):
    """PumpBaseline.expected_fthz 와 같은 식, 운영 JSON 계수."""
    c, hz, pt, mu = b["pump_coef"], d.Hz.to_numpy(float), d.PT.to_numpy(float), d.mu_rel.to_numpy(float)
    if b["material"] == "POL":
        h = hz / 1000.0
        return c[0] + c[1] * h + c[2] * h ** 2 + c[3] * (mu - 1.0)
    return c[0] + c[1] * (pt / hz * 1000.0) / mu


def main():
    rows, lv, dy = [], [], []
    for p in F.ORDER:
        c, src, cand, pt_mask, b = F.fit_sets(p)
        c = c[~c.excluded].copy()
        c["exp"] = expected_fthz(b, c)
        c["res"] = (c.FT_Hz / c.exp - 1) * 100
        c["part"] = np.where(c.split == "test", "post", "fit")
        c["day"] = op_day(c.t_start)
        c["hzl"] = c.Hz.round()
        # 사이클 파일의 운영 pump_resid 와 같은지 (같은 JSON 이면 0)
        chk = float(np.nanmax(np.abs(c.res - c.pump_resid))) if "pump_resid" in c else np.nan
        for part, d in c.groupby("part"):
            g = d.groupby("hzl").agg(act=("FT_Hz", "median"), exp=("exp", "median"), res=("res", "median"),
                                     n=("res", "size"))
            g = g[g.n >= LEVEL_MIN]
            for hz, v in g.iterrows():
                lv.append({"pump": p, "part": part, "Hz": hz, **v.to_dict()})
            rows.append({"pump": p, "material": b["material"], "part": part, "n": len(d),
                         "n_days": d.day.nunique(),
                         "act_med": float(d.FT_Hz.median()), "exp_med": float(d.exp.median()),
                         "res_med_%": float(d.res.median()), "res_spread_%": spread(d.res),
                         "res_p05_%": float(d.res.quantile(0.05)), "res_p95_%": float(d.res.quantile(0.95)),
                         "hz_level_bias_%": float((g.res.abs() * g.n).sum() / g.n.sum()),
                         "hz_level_worst_%": float(g.res.loc[g.res.abs().idxmax()]) if len(g) else np.nan,
                         "n_levels": len(g), "max_diff_vs_ops_pump_resid": chk})
        for day, d in c.groupby("day"):
            dy.append({"pump": p, "day": day, "part": d.part.iloc[0], "n": len(d),
                       "act": float(d.FT_Hz.median()), "exp": float(d.exp.median()),
                       "res": float(d.res.median())})
        print(p, "완료", flush=True)
    R, L, D = pd.DataFrame(rows), pd.DataFrame(lv), pd.DataFrame(dy)
    R.to_csv(HERE / "expected_vs_actual.csv", index=False, encoding="utf-8-sig")
    L.to_csv(HERE / "expected_vs_actual_levels.csv", index=False, encoding="utf-8-sig")
    D.to_csv(HERE / "expected_vs_actual_daily.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(R.round(4).to_string())
    plot(L, D)


def plot(L, D):
    # 03 — Hz 단계별 실제 vs 기대
    fig, axes = plt.subplots(2, 7, figsize=(22, 7.5))
    for ax, p in zip(axes.T.flat, F.ORDER):
        for part, mk, fill in (("fit", "o", "none"), ("post", "o", None)):
            g = L[(L.pump == p) & (L.part == part)].sort_values("Hz")
            if g.empty:
                continue
            ax.plot(g.Hz / 100, g.act, ls="none", marker=mk, ms=6, mfc=fill or C_ACT, mec=C_ACT, mew=1.2,
                    label=f"실제 ({'~10-04' if part == 'fit' else '10-05~'})")
            ax.plot(g.Hz / 100, g.exp, ls="none", marker="_", ms=12, mew=2.2, color=C_EXP,
                    label="기대 (운영 식)" if part == "post" else None)
        ax.set_title(p, fontsize=10, color=INK, loc="left")
        style(ax)
        ax.legend(fontsize=6.5, frameon=False, loc="best")
    for ax in axes[-1]:
        ax.set_xlabel("Hz", fontsize=8, color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("FT/Hz (단계 중앙값)", fontsize=8, color=MUTED)
    fig.suptitle(f"FT/Hz 실제 vs 운영 기준선 기대 — Hz 단계별 중앙값 ({LEVEL_MIN}사이클 이상). 위 POL, 아래 ISO",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(HERE / "03_FTHz_Hz단계_실제vs기대.png", dpi=100)
    plt.close(fig)

    # 04 — 날별 실제 vs 기대
    fig, axes = plt.subplots(2, 7, figsize=(22, 7.5), sharex=True)
    for ax, p in zip(axes.T.flat, F.ORDER):
        g = D[D.pump == p].sort_values("day")
        ax.plot(g.day, g.act, color=C_ACT, lw=2, marker="o", ms=3, label="실제")
        ax.plot(g.day, g.exp, color=C_EXP, lw=2, label="기대 (운영 식)")
        ax.axvline(F.TEST_START, color=MUTED, lw=0.8, ls="--")
        ax.set_title(p, fontsize=10, color=INK, loc="left")
        style(ax)
        ax.tick_params(axis="x", rotation=45)
        ax.legend(fontsize=6.5, frameon=False, loc="best")
    for ax in axes[:, 0]:
        ax.set_ylabel("FT/Hz (날 중앙값)", fontsize=8, color=MUTED)
    fig.suptitle("FT/Hz 실제 vs 운영 기준선 기대 — 날(06시 경계) 중앙값. 점선 = 10-05 (기준선 맞춘 구간 끝). 위 POL, 아래 ISO",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(HERE / "04_FTHz_날별_실제vs기대.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
