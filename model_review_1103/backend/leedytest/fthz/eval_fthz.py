"""펌프 기준선 FT/Hz 식이 실제 회전당 유량에 맞는지 — P1~P4 (POL).

    python model_review_1103/backend/leedytest/fthz/eval_fthz.py

운영 식 (backend pump_params.PumpBaseline.expected_fthz, POL):  FT/Hz = a + b·h + c·h² + d·(μ − 1),  h = Hz/1000
→ 기대 FT = Hz × (…) 이라 Hz³ 항이 생긴다. 운영 피처 pump_resid = (실측 FT/Hz ÷ 기대 − 1) × 100.

입력: leedytest/data/pressure/cycles.pkl (pressure/build_cycles.py, 운영 전처리로 만든 사이클, 09-14 ~ 11-19)
데이터 규칙 (HDI_MODEL/baseline/make_baselines.py 의 펌프 기준선과 같음)
- 알람·정지·수집 간격 사이클 제외, FT·Hz > 0, 펌프의 주된 안정 출처(기준선 JSON steady_src)만, 09-27 제외
- 맞춘 구간 = 10-05 전(학습+보정), 테스트 = 10-05 ~ (운영 기준선은 09-10 ~ 10-03 으로 맞췄다. 여기 데이터는 09-14 부터)

비교하는 식 (잔차 % = (실측 FT/Hz ÷ 식 − 1) × 100)
- ops   : 운영 기준선 계수 그대로 (= 운영 pump_resid)
- const : FT/Hz = r (기준선 r, 이상적인 펌프 — 회전당 유량 일정)
- quad  : 같은 2차식을 여기 데이터(맞춘 구간)로 다시 맞춤 — ops 와 다르면 계수(맞춘 기간) 문제
- lin   : a + b·h + d·(μ − 1)
- leak  : a + b·(PT/Hz × 1000)/μ (ISO 누설식을 POL 에 — 설계 문서는 POL 에 안 맞는다고 했다)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
LEEDY = HERE.parent
sys.path.insert(0, str(LEEDY / "pressure"))
from eval_pressure import robust_lstsq, spread  # noqa: E402

BASE_DIR = LEEDY.parent / "models" / "pump_cycle" / "baseline"
SRC = LEEDY / "data" / "pressure" / "cycles.pkl"
PUMPS = ["P1", "P2", "P3", "P4"]
TEST_START = pd.Timestamp("2026-10-05")
EXCLUDE_DAYS = [pd.Timestamp("2026-09-27")]
MIN_LEVEL = 200        # 맞춘 구간 Hz 단계 최소 사이클
MIN_DAY_LEVEL = 50     # 하루 안 Hz 단계 최소 사이클
MODELS = ["const", "ops", "quad", "lin", "leak"]
KO = {"const": "상수 r (이상 펌프)", "ops": "운영 2차식", "quad": "2차식 다시 맞춤", "lin": "1차식", "leak": "누설식(ISO형)"}
COL = {"const": "#a3a29d", "ops": "#2a78d6", "quad": "#1baf7a", "lin": "#eda100", "leak": "#e87ba4"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#ecebe7"
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def design(name, d):
    h, mu = d.Hz.to_numpy() / 1000.0, d.mu_rel.to_numpy()
    one = np.ones_like(h)
    if name == "quad":
        return np.c_[one, h, h ** 2, mu - 1]
    if name == "lin":
        return np.c_[one, h, mu - 1]
    if name == "leak":
        return np.c_[one, d.PT.to_numpy() / d.Hz.to_numpy() * 1000.0 / mu]
    raise KeyError(name)


def load(c, p):
    b = json.load(open(BASE_DIR / f"{p}.json", encoding="utf-8"))
    d = c[(c.pump == p) & ~c.flag_any.astype(bool)].dropna(subset=["FT", "PT", "Hz", "mu_rel"]).copy()
    d = d[(d.FT > 0) & (d.Hz > 0) & (d.steady_src == b["fitted_on"]["steady_src"])]
    d["t"] = pd.to_datetime(d.t_start)
    d["day"] = (d.t - pd.Timedelta(hours=6)).dt.normalize()          # 06시 기준 가동일
    d = d[~d.t.dt.normalize().isin(EXCLUDE_DAYS)]
    d["test"] = d.t >= TEST_START
    d["hz"] = d.Hz.round().astype(int)
    return d, b


def expected(name, d, b, coef=None):
    if name == "const":
        return np.full(len(d), b["r"])
    if name == "ops":
        c, h, mu = b["pump_coef"], d.Hz.to_numpy() / 1000.0, d.mu_rel.to_numpy()
        return c[0] + c[1] * h + c[2] * h ** 2 + c[3] * (mu - 1.0)
    return design(name, d) @ coef


def eta2(res, groups, min_n=MIN_LEVEL):
    """Hz 단계가 잔차 분산을 얼마나 설명하나 (0 = 단계 영향 없음). min_n 사이클 이상 단계만 (단계별 편향과 같은 기준)."""
    groups = np.asarray(groups)
    cnt = pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()
    res, groups = np.asarray(res)[cnt >= min_n], groups[cnt >= min_n]
    s = pd.Series(res).groupby(groups)
    tot = np.sum((res - res.mean()) ** 2)
    between = np.sum(s.size() * (s.mean() - res.mean()) ** 2)
    return float(between / tot) if tot > 0 else np.nan


def level_table(d, res, min_n):
    g = pd.DataFrame({"hz": d.hz.to_numpy(), "r": res}).groupby("hz").r.agg(["median", "size"])
    return g[g["size"] >= min_n]


def daily_level_range(d, res):
    s = pd.DataFrame({"day": d.day.to_numpy(), "hz": d.hz.to_numpy(), "r": res})
    g = s.groupby(["day", "hz"]).r.agg(["median", "size"])
    g = g[g["size"] >= MIN_DAY_LEVEL]["median"]
    rng = g.groupby(level=0).agg(lambda x: x.max() - x.min() if len(x) >= 2 else np.nan).dropna()
    return float(rng.median()) if len(rng) else np.nan


def temp_slope(d, res):
    x = d.T_C.to_numpy() - 22.0
    if np.ptp(x) < 0.5:
        return np.nan
    coef, _ = robust_lstsq(np.c_[np.ones(len(x)), x], res + 100.0)
    return float(coef[1])


def main():
    c = pd.read_pickle(SRC)
    rows, levels, keep = [], [], {}
    for p in PUMPS:
        d, b = load(c, p)
        fit, te = d[~d.test], d[d.test]
        hz_lo, hz_hi = fit.Hz.quantile(0.005), fit.Hz.quantile(0.995)
        check = float(np.nanmax(np.abs((d.FT_Hz / expected("ops", d, b) - 1) * 100 - d.pump_resid)))
        coefs = {}
        for m in ["quad", "lin", "leak"]:
            coefs[m], _ = robust_lstsq(design(m, fit), fit.FT_Hz.to_numpy())
        for m in MODELS:
            e = expected(m, d, b, coefs.get(m))
            res = (d.FT_Hz.to_numpy() / e - 1) * 100
            keep[(p, m)] = res
            f, t = ~d.test.to_numpy(), d.test.to_numpy()
            lv_f, lv_t = level_table(fit, res[f], MIN_LEVEL), level_table(te, res[t], MIN_LEVEL)
            outside = lv_t[(lv_t.index < hz_lo) | (lv_t.index > hz_hi)]
            rows.append({
                "pump": p, "model": m, "n_fit": int(f.sum()), "n_test": int(t.sum()),
                "fit_med_%": float(np.median(res[f])), "fit_spread_%": spread(res[f]),
                "fit_eta2_hz": eta2(res[f], fit.hz), "fit_hz_range_%p": float(np.ptp(lv_f["median"])) if len(lv_f) > 1 else np.nan,
                "fit_temp_slope_%/C": temp_slope(fit, res[f]),
                "test_med_%": float(np.median(res[t])), "test_spread_%": spread(res[t]),
                "test_eta2_hz": eta2(res[t], te.hz), "test_daily_hz_range_%p": daily_level_range(te, res[t]),
                "test_levels_outside_fit": len(outside),
                "test_outside_bias_%": float(outside["median"].abs().max()) if len(outside) else np.nan,
                "coef": json.dumps([round(float(x), 6) for x in (coefs[m] if m in coefs else
                                                                 (b["pump_coef"] if m == "ops" else [b["r"]]))]),
                "ops_check": check if m == "ops" else np.nan,
                "fit_hz_range": f"{hz_lo:.0f}~{hz_hi:.0f}", "fit_T": f"{fit.T_C.quantile(0.01):.1f}~{fit.T_C.quantile(0.99):.1f}"})
            for part, lv in (("fit", lv_f), ("test", lv_t)):
                for hz, r in lv.iterrows():
                    levels.append({"pump": p, "model": m, "part": part, "Hz": hz, "n": int(r["size"]),
                                   "res_med_%": round(float(r["median"]), 4),
                                   "outside_fit": bool(hz < hz_lo or hz > hz_hi)})
        keep[(p, "data")] = d
        keep[(p, "base")] = b
        keep[(p, "coefs")] = coefs
        keep[(p, "range")] = (hz_lo, hz_hi)
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "eval_fthz.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(levels).to_csv(HERE / "hz_level_resid.csv", index=False, encoding="utf-8-sig")
    plots(keep, R)
    pd.set_option("display.width", 250)
    cols = ["pump", "model", "n_fit", "fit_med_%", "fit_spread_%", "fit_eta2_hz", "fit_hz_range_%p", "fit_temp_slope_%/C",
            "test_med_%", "test_spread_%", "test_eta2_hz", "test_daily_hz_range_%p", "test_levels_outside_fit",
            "test_outside_bias_%"]
    print(R[cols].round(3).to_string(index=False))
    print(R[R.model == "ops"][["pump", "ops_check", "fit_hz_range", "fit_T", "coef"]].to_string(index=False))
    print(R[R.model.isin(["quad", "lin", "leak"])][["pump", "model", "coef"]].to_string(index=False))


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)


def plots(keep, R):
    # 1. Hz 대 FT/Hz — 단계별 실측과 식
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for ax, p in zip(axes.flat, PUMPS):
        d, b = keep[(p, "data")], keep[(p, "base")]
        lo, hi = keep[(p, "range")]
        for part, mk, col in ((False, "o", "#52514e"), (True, "s", "#eb6834")):
            x = d[d.test == part]
            g = x.groupby("hz").FT_Hz.agg(["median", "size", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
            g.columns = ["med", "n", "q1", "q3"]
            g = g[g.n >= MIN_LEVEL]
            ax.errorbar(g.index, g.med, yerr=[g.med - g.q1, g.q3 - g.med], fmt=mk, ms=5, color=col, ecolor=col,
                        mfc=col if not part else "white", zorder=4,
                        label="맞춘 구간 (~10-04) Hz 단계 중앙값" if not part else "테스트 (10-05~) Hz 단계 중앙값")
        allhz = d.groupby("hz").size()
        allhz = allhz[allhz >= MIN_LEVEL].index
        grid = np.linspace(min(allhz.min(), lo) * 0.97, max(allhz.max(), hi) * 1.03, 300)
        mu = np.full_like(grid, float(d[~d.test].mu_rel.median()))
        c = b["pump_coef"]
        ops = c[0] + c[1] * grid / 1000 + c[2] * (grid / 1000) ** 2 + c[3] * (mu - 1)
        inside = (grid >= lo) & (grid <= hi)
        ax.plot(grid[inside], ops[inside], color=COL["ops"], lw=2.2, zorder=3, label="운영 2차식")
        ax.plot(grid, ops, color=COL["ops"], lw=1, ls="--", zorder=3)
        ax.axhline(b["r"], color=COL["const"], lw=1.2, ls=":", label=f"상수 r = {b['r']:.4f}")
        ax.axvspan(lo, hi, color="#f3f2ee", lw=0, zorder=0)
        ax.set_title(f"{p} · 맞춘 구간 Hz {lo:.0f}~{hi:.0f} (회색 띠)", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Hz 지령", fontsize=8, color=MUTED)
        ax.set_ylabel("FT/Hz (회전당 유량)", fontsize=8, color=MUTED)
        style(ax)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="best")
    fig.suptitle("회전당 유량 FT/Hz — Hz 단계별 실측 중앙값(막대 25~75%)과 운영 기준선 곡선 (점선 = 맞춘 범위 밖, 탱크 온도 중앙값의 μ)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "01_FT_Hz_곡선.png", dpi=100)
    plt.close(fig)

    # 2. Hz 단계별 잔차 (운영 식 vs 상수 r)
    lv = pd.read_csv(HERE / "hz_level_resid.csv", encoding="utf-8-sig")
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, p in zip(axes.flat, PUMPS):
        for m, dx in (("const", -0.2), ("ops", 0.2)):
            for part, mk in (("fit", "o"), ("test", "s")):
                g = lv[(lv.pump == p) & (lv.model == m) & (lv.part == part)]
                ax.scatter(g.Hz + dx * 0, g["res_med_%"], s=40, marker=mk, color=COL[m],
                           facecolors=COL[m] if part == "fit" else "white", zorder=3,
                           label=f"{KO[m]} · {'맞춘 구간' if part == 'fit' else '테스트'}")
            g = lv[(lv.pump == p) & (lv.model == m) & (lv.part == "test") & lv.outside_fit]
            ax.scatter(g.Hz, g["res_med_%"], s=140, facecolors="none", edgecolors="#e34948", lw=1.2, zorder=4)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(f"{p} — 빨간 원: 테스트에서 처음 쓴 맞춘 범위 밖 Hz", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Hz 지령", fontsize=8, color=MUTED)
        ax.set_ylabel("잔차 중앙값 (%)", fontsize=8, color=MUTED)
        style(ax)
    axes[0, 0].legend(fontsize=7.5, frameon=False, ncol=2)
    fig.suptitle("Hz 단계별 잔차 (실측 FT/Hz ÷ 식 − 1) — 0 에 모일수록 식이 단계 차이를 설명한다", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "02_Hz단계_잔차.png", dpi=100)
    plt.close(fig)

    # 3. 일별 잔차 (운영 식) + 하루 안 25~75%
    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True)
    for ax, p in zip(axes, PUMPS):
        d = keep[(p, "data")]
        for m in ("const", "ops"):
            s = pd.Series(keep[(p, m)], index=d.index).groupby(d.day)
            med, q1, q3 = s.median(), s.quantile(0.25), s.quantile(0.75)
            x = med.index + pd.Timedelta(hours=15)
            if m == "ops":
                ax.fill_between(x, q1, q3, color=COL[m], alpha=0.15, lw=0)
            ax.plot(x, med, color=COL[m], lw=1.8 if m == "ops" else 1.2, marker="o", ms=2, label=KO[m])
        ax.axvspan(d.day.min(), TEST_START, color="#f3f2ee", lw=0, zorder=0)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_ylabel(f"{p}\n잔차 (%)", fontsize=9, color=MUTED)
        style(ax)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("일별 잔차 중앙값 (띠: 운영 식 하루 안 25~75%) — 회색 띠 = 맞춘 구간", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "03_일별_잔차.png", dpi=100)
    plt.close(fig)

    # 4. 모델별 지표
    mets = [("fit_eta2_hz", "맞춘 구간 η² (Hz 단계가 설명하는 잔차 분산, 0 이 좋음)"),
            ("fit_hz_range_%p", "맞춘 구간 Hz 단계 사이 편향 (%p)"),
            ("test_daily_hz_range_%p", "테스트 하루 안 Hz 단계 사이 편향 (%p)"),
            ("fit_spread_%", "맞춘 구간 잔차 퍼짐 (%)")]
    fig, axes = plt.subplots(len(mets), 1, figsize=(13, 10), sharex=True)
    x = np.arange(len(PUMPS))
    w = 0.16
    for ax, (m, title) in zip(axes, mets):
        for k, mo in enumerate(MODELS):
            v = R[R.model == mo].set_index("pump").reindex(PUMPS)[m]
            ax.bar(x + (k - 2) * w, v, w * 0.92, color=COL[mo], label=KO[mo], zorder=2)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        style(ax)
    axes[0].legend(fontsize=8, frameon=False, ncol=5, loc="upper left")
    axes[-1].set_xticks(x, PUMPS)
    fig.suptitle("FT/Hz 식 비교 — P1~P4", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "04_식별_지표.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
