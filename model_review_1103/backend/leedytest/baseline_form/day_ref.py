"""그날 기동 직후 기준(FT/Hz_0, T_0 …) 대비 펌프 잔차 — 히트맵과 식 후보 비교.

    python model_review_1103/backend/leedytest/baseline_form/day_ref.py

기준 (가동일 = 06시 경계)
- 그날 첫 사이클 시각 t_s. 기준 창 = t_s + REF_FROM 분 뒤부터 처음 REF_N 사이클 (REF_MAX 분 안에 다 모인 날만)
- 기준값 = 창 안 중앙값: FT/Hz_0, T_0, μ_0, Hz_0, PT_0, q_0 = PT_0/Hz_0×1000
- 대상 = 기준 창이 끝난 뒤의 그날 사이클

변수 (사이클 − 기준)
  dT = T − T_0,  μ/μ_0,  dh = (Hz − Hz_0)/1000,  dPT = PT − PT_0,  dq = q − q_0,  dq_μ = q/μ − q_0/μ_0
  절대값 T, Hz, PT, q, 경과 분
목표  y% = (FT/Hz ÷ FT/Hz_0 − 1) × 100

식 후보 (FT/Hz − FT/Hz_0 를 맞춤, 계수는 펌프별 train+val(~10-04), 평가는 test(10-05 ~ 11-26))
사이클 집합은 forms.fit_sets 와 같다.
출력 day_ref_corr.csv, day_ref_forms.csv, 07_기준대비_상관.png
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import forms as F  # noqa: E402
from eval_physics import op_day, spread, INK, MUTED  # noqa: E402

HERE = F.HERE
REF_FROM, REF_N, REF_MAX = 5.0, 10, 30.0          # 분, 사이클, 분
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

VARS = [("dT", "T - T0"), ("mu_r", "μ / μ0"), ("dh", "Hz - Hz0"), ("dPT", "PT - PT0"), ("dq", "q - q0"),
        ("dq_mu", "q/μ - q0/μ0"), ("T_C", "T"), ("Hz", "Hz"), ("PT", "PT"), ("q", "q = PT/Hz"),
        ("elapsed", "경과 분")]

# 식 후보 — FT/Hz − FT/Hz_0 = X·β  (상수항 없음: 기준 시점에서 0)
FORMS = {
    "기준만":            [],
    "+ c·dT":            ["dT"],
    "+ Hz 2차":          ["dh", "dh2"],
    "+ k·dq":            ["dq"],
    "+ k·dq_μ":          ["dq_mu"],
    "Hz 2차 + k·dq":     ["dh", "dh2", "dq"],
    "Hz 2차 + k·dq_μ":   ["dh", "dh2", "dq_mu"],
    "Hz 2차 + k·dq + c·dT": ["dh", "dh2", "dq", "dT"],
    "Hz 2차 + k·dq_μ + c·dT": ["dh", "dh2", "dq_mu", "dT"],
}


def with_ref(c):
    """가동일별 기준 창 중앙값을 붙이고, 창이 끝난 뒤 사이클만 남긴다."""
    c = c.sort_values("t_start").copy()
    c["day"] = op_day(c.t_start)
    c["q"] = c.PT / c.Hz * 1000.0
    t_s = c.groupby("day").t_start.transform("min")
    c["elapsed"] = (c.t_start - t_s).dt.total_seconds() / 60.0
    w = c[c.elapsed >= REF_FROM].groupby("day").head(REF_N)
    ref = w.groupby("day").agg(n_ref=("FT_Hz", "size"), FTHz0=("FT_Hz", "median"), T0=("T_C", "median"),
                               mu0=("mu_rel", "median"), Hz0=("Hz", "median"), PT0=("PT", "median"),
                               ref_end=("elapsed", "max"))
    ref = ref[(ref.n_ref >= REF_N) & (ref.ref_end <= REF_MAX)]
    ref["q0"] = ref.PT0 / ref.Hz0 * 1000.0
    d = c.join(ref, on="day", how="inner")
    d = d[d.elapsed > d.ref_end]
    d["y"] = (d.FT_Hz / d.FTHz0 - 1) * 100
    d["dFTHz"] = d.FT_Hz - d.FTHz0
    d["dT"] = d.T_C - d.T0
    d["mu_r"] = d.mu_rel / d.mu0
    d["dh"] = (d.Hz - d.Hz0) / 1000.0
    d["dh2"] = (d.Hz / 1000.0) ** 2 - (d.Hz0 / 1000.0) ** 2
    d["dPT"] = d.PT - d.PT0
    d["dq"] = d.q - d.q0
    d["dq_mu"] = d.q / d.mu_rel - d.q0 / d.mu0
    return d, ref


def robust_diff_lstsq(X, y, k=5.0):
    """0 근처 차이값용: 잔차 5·MAD 밖을 한 번 빼고 다시 맞춘다 (forms.robust_lstsq 의 비율 기준 대신 절대 잔차)."""
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ coef
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    keep = np.abs(r - np.median(r)) <= max(k * mad, 1e-9)
    return np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]


def fit_eval(d, cols):
    fit, test = d[d.split != "test"], d[d.split == "test"]
    if cols:
        X = fit[cols].to_numpy(float)
        coef = robust_diff_lstsq(X, fit.dFTHz.to_numpy(float))
        pred = test[cols].to_numpy(float) @ coef
    else:
        coef, pred = np.array([]), np.zeros(len(test))
    res = (test.FT_Hz - (test.FTHz0 + pred)) / (test.FTHz0 + pred) * 100
    g = pd.DataFrame({"hz": test.Hz.round(), "r": res}).groupby("hz").r.agg(["median", "size"])
    g = g[g["size"] >= 100]
    return {"spread_%": spread(res), "med_%": float(np.median(res)),
            "p05_%": float(np.quantile(res, 0.05)), "p95_%": float(np.quantile(res, 0.95)),
            "hz_level_bias_%": float((g["median"].abs() * g["size"]).sum() / g["size"].sum()),
            "coef": np.round(coef, 6).tolist()}


def main():
    corr, frm, refs = [], [], []
    for p in F.ORDER:
        c = F.fit_sets(p)[0]
        c = c[~c.excluded]
        d, ref = with_ref(c)
        refs.append({"pump": p, "days": int(c.t_start.pipe(op_day).nunique()), "days_ref": len(ref),
                     "n": len(d), "n_test": int((d.split == "test").sum())})
        for part, dd in (("fit", d[d.split != "test"]), ("test", d[d.split == "test"])):
            for v, _ in VARS:
                corr.append({"pump": p, "part": part, "var": v,
                             "rho": float(dd[["y", v]].corr(method="spearman").iloc[0, 1])})
        for name, cols in FORMS.items():
            frm.append({"pump": p, "form": name, **fit_eval(d, cols)})
        print(p, "완료", flush=True)
    C, Fm, Rf = pd.DataFrame(corr), pd.DataFrame(frm), pd.DataFrame(refs)
    C.to_csv(HERE / "day_ref_corr.csv", index=False, encoding="utf-8-sig")
    Fm.to_csv(HERE / "day_ref_forms.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(Rf.to_string(index=False))
    print(Fm.pivot(index="pump", columns="form", values="spread_%").reindex(F.ORDER)[list(FORMS)].round(3).to_string())
    print(Fm.pivot(index="pump", columns="form", values="hz_level_bias_%").reindex(F.ORDER)[list(FORMS)].round(3).to_string())
    plot(C)


def plot(C):
    cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f2f1ed", "#eb6834"])
    order = [p for p in F.ORDER if p.startswith("P")] + [p for p in F.ORDER if p.startswith("I")]
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.2), sharey=True, layout="constrained")
    for ax, part, title in ((axes[0], "fit", "train+val (~10-04)"), (axes[1], "test", "test (10-05 ~ 11-26)")):
        M = C[C.part == part].pivot(index="pump", columns="var", values="rho").reindex(order)[[v for v, _ in VARS]]
        im = ax.imshow(M.to_numpy(), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                val = M.iat[i, j]
                ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if abs(val) > 0.6 else INK)
        ax.set_xticks(range(len(VARS)), [lab for _, lab in VARS], rotation=40, ha="right", fontsize=9)
        ax.set_yticks(range(len(order)), order, fontsize=9)
        ax.axhline(6.5, color="white", lw=3)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0, colors=MUTED)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
    cb.set_label("Spearman ρ", fontsize=9, color=MUTED)
    fig.suptitle(f"(FT/Hz ÷ FT/Hz0 - 1) 와 각 변수의 순위상관 — 기준(0) = 그날 첫 사이클 {REF_FROM:.0f}분 뒤부터 {REF_N}사이클 중앙값",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.savefig(HERE / "07_기준대비_상관.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
