"""기준선 식의 점도항이 맞는지 — 14대, 맞춘 구간(~10-04) 과 그 뒤(10-05 ~ 11-26).

    python model_review_1103/backend/leedytest/baseline_form/eval_physics.py

식은 원래 규칙·원래 구간으로 맞추고(forms.Baseline), 잔차를 맞춘 구간과 그 뒤로 나눠 본다.
그 뒤 구간에는 펌프 교체·노즐 조정 같은 실제 수준 변화가 섞여 있으므로 **하루 안** 지표를 주로 본다
(잔차에서 그날(06시 경계 가동일) 중앙값을 빼면 날 사이 수준 변화는 지워진다).

지표 (잔차 % : 펌프 = (FT/Hz ÷ 기대 − 1)×100, 압력 = (PT ÷ 기대 − 1)×100)
- spread_day   : 하루 안 퍼짐 (그날 중앙값을 뺀 잔차의 1.4826·MAD)
- T_slope_day  : 하루 안 온도 기울기 %/℃ (그날 중앙값을 뺀 잔차 ~ 그날 중앙값을 뺀 온도). 점도항이 맞으면 0
                 [lo, hi] = 날 묶음 부트스트랩 95% (200회)
- hz_day_range : 하루 안 Hz 단계(50사이클 이상) 사이 잔차 중앙값 차이의 날별 중앙값 (%p)
- 점도 지수 격자 (physics_grid.csv) — 점도가 얼마나 들어가야 맞는지 데이터가 고르게
  ISO 펌프 : FT/Hz = a + b·q/μⁿ,  q = PT/Hz×1000      (운영 n = 1, 점도 없음 n = 0)
  압력     : PT = c + R·μᵐ·FT_e + K·FT_e²             (운영 m = 1, 점도 없음 m = 0)
  n·m 마다 원래 규칙으로 맞추고 하루 안 온도 기울기를 잰다 → 기울기가 0 을 지나는 지수 = physics_grid_zero.csv
  (POL 펌프식은 d·(μ−1) 의 d 가 자유 계수라 격자가 필요 없다 — quad_mu vs quad 로 본다)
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
import forms as F  # noqa: E402

DAY_LEVEL_MIN = 50
N_BOOT = 200
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#ecebe7"
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
COL = {"const": "#a3a29d", "quad_mu": "#2a78d6", "quad": "#1baf7a", "leak_mu": "#eb6834", "leak": "#e87ba4",
       "pt_mu": "#2a78d6", "pt": "#1baf7a"}


def op_day(t):
    return (t - pd.Timedelta(hours=6)).dt.normalize()


def demean(v, day):
    return v - pd.Series(v).groupby(day).transform("median").to_numpy()


def spread(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def t_slope(res, T, day, rng=None):
    """하루 안 기울기 (%/℃). 5·퍼짐 밖 점은 뺀다. rng 가 있으면 날 묶음 부트스트랩 95%."""
    r, t = demean(res, day), demean(T, day)
    ok = np.isfinite(r) & np.isfinite(t) & (np.abs(r) <= 5 * max(spread(r), 1e-6))
    r, t, day = r[ok], t[ok], np.asarray(day)[ok]

    def slope(rr, tt):
        v = np.sum(tt * tt)
        return float(np.sum(tt * rr) / v) if v > 0 else np.nan
    s = slope(r, t)
    if rng is None:
        return s, np.nan, np.nan
    days = pd.unique(day)
    sxx = pd.Series(t * t).groupby(day).sum()
    sxy = pd.Series(t * r).groupby(day).sum()
    bs = []
    for _ in range(N_BOOT):
        pick = rng.choice(days, len(days))
        bs.append(sxy.loc[pick].sum() / sxx.loc[pick].sum())
    return s, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def hz_day_range(res, hz, day):
    g = pd.DataFrame({"d": day, "hz": np.round(hz), "r": res}).groupby(["d", "hz"]).r.agg(["median", "size"])
    g = g[g["size"] >= DAY_LEVEL_MIN]["median"]
    rng = g.groupby(level=0).agg(lambda x: x.max() - x.min() if len(x) >= 2 else np.nan).dropna()
    return float(rng.median()) if len(rng) else np.nan


EXP_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def zero_cross(x, y):
    """y(x) 가 0 을 지나는 x (선형 보간). 없으면 NaN."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    for i in range(len(x) - 1):
        if np.sign(y[i]) != np.sign(y[i + 1]):
            return float(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    return np.nan


def grid_scan(p, mat, c, cand, pt_mask, rng):
    """점도 지수 격자 — 원래 규칙·구간으로 맞추고, 맞춘 구간·그 뒤의 하루 안 온도 기울기와 퍼짐.
    ISO 펌프식 a + b·q/μⁿ, 압력식 c + R·μᵐ·FT_e + K·FT_e² (POL 펌프식은 d 가 자유 계수라 격자 없음)."""
    rows = []
    kinds = [("pt", f"pt^{m}") for m in EXP_GRID]
    if mat == "ISO":
        kinds = [("pump", f"leak^{n}") for n in EXP_GRID] + kinds
    for kind, form in kinds:
        bl = F.Baseline(p, mat, form if kind == "pump" else F.OPS_PUMP[mat], form if kind == "pt" else F.OPS_PT,
                        cand, pt_mask)
        for part in ("fit", "post"):
            d = c[c.part == part]
            if kind == "pt" and part == "fit":
                d = d[d.healthy]
            day = d.day_op.to_numpy()
            res = ((d.FT_Hz / bl.expected_fthz(d) - 1) * 100 if kind == "pump"
                   else (d.PT / bl.expected_pt(d) - 1) * 100).to_numpy()
            s, lo, hi = t_slope(res, d.T_C.to_numpy(), day, rng)
            rows.append({"pump": p, "material": mat, "kind": kind, "exp": float(form.split("^")[1]), "part": part,
                         "T_slope_day_%/C": s, "T_slope_lo": lo, "T_slope_hi": hi,
                         "spread_day_%": spread(demean(res, day)), "spread_%": spread(res),
                         "coef": np.round(bl.pump_coef if kind == "pump" else bl.pt_coef, 6).tolist()})
    return rows


def main():
    rng = np.random.default_rng(0)
    settings = __import__("json").load(open(F.BASE_DIR.parent / "pump_settings.json", encoding="utf-8"))
    rows, exps, checks, bins = [], [], [], []
    for p in F.ORDER:
        c, src, cand, pt_mask, b = F.fit_sets(p)
        mat = b["material"]
        B = settings["materials"][settings["pumps"][p]["material"]]["B"]
        checks.append(F.ops_check(p))
        c = c[~c.excluded].copy()
        c["day_op"] = op_day(c.t_start)
        c["part"] = np.where(c.split == "test", "post", "fit")
        c["healthy"] = False
        c.loc[cand.index[pt_mask.to_numpy()], "healthy"] = True
        pump_forms = list(F.PUMP_FORMS)
        bls = {pf: F.Baseline(p, mat, pf, F.OPS_PT, cand, pt_mask) for pf in pump_forms}
        bls_pt = {ptf: F.Baseline(p, mat, F.OPS_PUMP[mat], ptf, cand, pt_mask) for ptf in F.PT_FORMS}
        for part in ("fit", "post"):
            d = c[c.part == part]
            day = d.day_op.to_numpy()
            for kind, items in (("pump", bls), ("pt", bls_pt)):
                for form, bl in items.items():
                    dd = d[d.healthy] if (kind == "pt" and part == "fit") else d   # 압력식 맞춘 구간 = 건강 시간
                    dday = dd.day_op.to_numpy()
                    res = ((dd.FT_Hz / bl.expected_fthz(dd) - 1) * 100 if kind == "pump"
                           else (dd.PT / bl.expected_pt(dd) - 1) * 100).to_numpy()
                    s, lo, hi = t_slope(res, dd.T_C.to_numpy(), dday, rng)
                    rows.append({"pump": p, "material": mat, "kind": kind, "form": form, "part": part, "n": len(dd),
                                 "n_days": int(pd.Series(dday).nunique()),
                                 "med_%": float(np.median(res)), "spread_%": spread(res),
                                 "spread_day_%": spread(demean(res, dday)),
                                 "T_slope_day_%/C": s, "T_slope_lo": lo, "T_slope_hi": hi,
                                 "hz_day_range_%p": hz_day_range(res, dd.Hz.to_numpy(), dday),
                                 "T_day_sd": float(np.std(demean(dd.T_C.to_numpy(), dday))),
                                 "coef": np.round(bl.pump_coef if kind == "pump" else bl.pt_coef, 6).tolist()})
                    if part == "post" and form in (F.OPS_PUMP[mat], "leak", "quad", "pt_mu", "pt"):
                        td = demean(dd.T_C.to_numpy(), dday)
                        rd = demean(res, dday)
                        bb = pd.cut(td, np.arange(-3, 3.01, 0.5))
                        g = pd.DataFrame({"b": bb, "r": rd}).groupby("b", observed=True).r.agg(["median", "size"])
                        for k, v in g.iterrows():
                            bins.append({"pump": p, "kind": kind, "form": form, "T_dev": k.mid, "res_dev": v["median"],
                                         "n": int(v["size"])})
        g = grid_scan(p, mat, c, cand, pt_mask, rng)
        for r_ in g:
            r_.update({"B": B, "verified": settings["pumps"][p]["verified"]})
        exps += g
        print(p, "완료", flush=True)
    R = pd.DataFrame(rows)
    E = pd.DataFrame(exps)
    R.to_csv(HERE / "physics_eval.csv", index=False, encoding="utf-8-sig")
    E.to_csv(HERE / "physics_grid.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(checks).to_csv(HERE / "ops_refit_check.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(bins).to_csv(HERE / "physics_T_bins.csv", index=False, encoding="utf-8-sig")
    plot(R, pd.DataFrame(bins))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    cols = ["pump", "kind", "form", "part", "n", "spread_%", "spread_day_%", "T_slope_day_%/C", "T_slope_lo",
            "T_slope_hi", "hz_day_range_%p", "T_day_sd"]
    print(R[cols].round(3).to_string(index=False))
    print(E.drop(columns="coef").round(3).to_string(index=False))
    zc = [{"pump": p, "kind": k, "part": pt, "zero_exp": zero_cross(g.exp, g["T_slope_day_%/C"]),
           "best_spread_exp": float(g.exp.iloc[int(np.argmin(g["spread_day_%"].to_numpy()))])}
          for (p, k, pt), g in E.groupby(["pump", "kind", "part"], sort=False)]
    pd.DataFrame(zc).to_csv(HERE / "physics_grid_zero.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(zc).round(2).to_string(index=False))
    print(pd.DataFrame(checks).to_string(index=False))


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)


def plot(R, Bn):
    for kind, forms_, fname, title in (
            ("pump", None, "01_펌프잔차_온도.png", "펌프 잔차 — 하루 안 온도 편차(℃)별 하루 안 잔차 편차 중앙값, 10-05~11-26"),
            ("pt", ["pt_mu", "pt"], "02_압력비_온도.png", "압력/기대 — 하루 안 온도 편차(℃)별 하루 안 잔차 편차 중앙값, 10-05~11-26")):
        fig, axes = plt.subplots(2, 7, figsize=(22, 7), sharex=True)
        for ax, p in zip(axes.T.flat, F.ORDER):
            mat = "ISO" if p.startswith("I") else "POL"
            fl = forms_ or ([F.OPS_PUMP[mat], "leak" if mat == "ISO" else "quad"])
            for f in fl:
                g = Bn[(Bn.pump == p) & (Bn.kind == kind) & (Bn.form == f) & (Bn.n >= 200)]
                lab = (F.PUMP_FORMS if kind == "pump" else F.PT_FORMS)[f][0]
                ax.plot(g.T_dev, g.res_dev, marker="o", ms=4, lw=1.8, color=COL[f], label=lab)
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.set_title(p, fontsize=10, color=INK, loc="left")
            style(ax)
            ax.legend(fontsize=6.5, frameon=False, loc="best")
        for ax in axes[-1]:
            ax.set_xlabel("온도 − 그날 중앙값 (℃)", fontsize=8, color=MUTED)
        axes[0, 0].set_ylabel("잔차 − 그날 중앙값 (%)", fontsize=8, color=MUTED)
        fig.suptitle(title + " (0.5℃ 칸, 200사이클 이상)", x=0.01, ha="left", fontsize=11, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(HERE / fname, dpi=100)
        plt.close(fig)


if __name__ == "__main__":
    main()
