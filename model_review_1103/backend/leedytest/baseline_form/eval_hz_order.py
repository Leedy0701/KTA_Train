"""POL 펌프식의 Hz 차수 — 상수 · 1차 · 2차(운영) · 3차, 모두 + d·(μ−1).

    python model_review_1103/backend/leedytest/baseline_form/eval_hz_order.py

맞추기는 forms.Baseline (make_baselines.fit_pump 규칙) 그대로, 평가는 10-05 ~ 11-26.
지표
- spread_day_% : 그날 중앙값을 뺀 잔차의 1.4826·MAD
- hz_day_range_%p : 같은 날 안에서 Hz 단계별 잔차 중앙값의 최대 − 최소 (날별 값의 중앙값)
- hz_level_bias : Hz 단계별 (잔차 − 그날 중앙값) 중앙값 → hz_order_levels.csv
- Hz 범위 : 맞춘 구간에서 쓴 Hz 단계 vs 그 뒤 구간 — 맞춘 범위 밖 비율
"""
import numpy as np
import pandas as pd

import forms as F
from eval_physics import op_day, demean, spread, hz_day_range

HERE = F.HERE
F.PUMP_FORMS.update({
    "const_mu": ("상수 + 점도", lambda h, mu, q: [np.ones_like(h), mu - 1]),
    "lin_mu":   ("Hz 1차 + 점도", lambda h, mu, q: [np.ones_like(h), h, mu - 1]),
    "cubic_mu": ("Hz 3차 + 점도", lambda h, mu, q: [np.ones_like(h), h, h ** 2, h ** 3, mu - 1]),
})
ORDERS = ["const_mu", "lin_mu", "quad_mu", "cubic_mu"]
LEVEL_MIN = 200


def main():
    rows, lv = [], []
    for p in [x for x in F.ORDER if x.startswith("P")]:
        c, src, cand, pt_mask, b = F.fit_sets(p)
        c = c[~c.excluded].copy()
        c["day_op"] = op_day(c.t_start)
        post = c[c.split == "test"]
        fit_lv = cand.Hz.round().value_counts()
        fit_lv = fit_lv[fit_lv >= LEVEL_MIN]
        lo, hi = fit_lv.index.min(), fit_lv.index.max()
        out_frac = float(((post.Hz < lo) | (post.Hz > hi)).mean())
        unseen = float((~post.Hz.round().isin(fit_lv.index)).mean())
        for form in ORDERS:
            bl = F.Baseline(p, "POL", form, F.OPS_PT, cand, pt_mask)
            for part, d in (("fit", cand), ("post", post)):
                day = op_day(d.t_start).to_numpy()
                res = ((d.FT_Hz / bl.expected_fthz(d) - 1) * 100).to_numpy()
                rows.append({"pump": p, "form": form, "part": part, "n": len(d),
                             "fit_hz_lo": lo, "fit_hz_hi": hi, "n_fit_levels": len(fit_lv),
                             "post_out_of_range": out_frac, "post_unseen_level": unseen,
                             "med_%": float(np.median(res)), "spread_%": spread(res),
                             "spread_day_%": spread(demean(res, day)),
                             "hz_day_range_%p": hz_day_range(res, d.Hz.to_numpy(), day),
                             "coef": np.round(bl.pump_coef, 6).tolist()})
                g = pd.DataFrame({"hz": d.Hz.round().to_numpy(), "r": demean(res, day)}) \
                    .groupby("hz").r.agg(["median", "size"])
                for hz, v in g[g["size"] >= LEVEL_MIN].iterrows():
                    lv.append({"pump": p, "form": form, "part": part, "Hz": hz, "bias_%": v["median"],
                               "n": int(v["size"]), "in_fit": hz in fit_lv.index})
        print(p, "완료", flush=True)
    R, L = pd.DataFrame(rows), pd.DataFrame(lv)
    R.to_csv(HERE / "hz_order_eval.csv", index=False, encoding="utf-8-sig")
    L.to_csv(HERE / "hz_order_levels.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(R[R.part == "post"].drop(columns=["coef", "part"]).round(3).to_string())
    # 단계별 편향의 크기 (단계 중앙값 절대값의 사이클 가중 평균)
    L["abs_w"] = L["bias_%"].abs() * L.n
    s = L.groupby(["pump", "form", "part"]).apply(lambda x: x.abs_w.sum() / x.n.sum()).unstack(["part"])
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
