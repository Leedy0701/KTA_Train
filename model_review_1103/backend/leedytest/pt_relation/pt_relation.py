"""토출 압력 PT 는 회전수(Hz)와 실제 유량(FT) 중 어느 쪽에 더 묶여 있나 — 실험 E1·E2·E3.

    python model_review_1103/backend/leedytest/pt_relation/pt_relation.py

입력: leedytest/data/pressure/cycles.pkl (운영 전처리 사이클), 기준선 JSON (건강일 — pressure/eval_pressure.load_pump 그대로)
E1 설명력: 건강 사이클(10-05 전)에서 같은 꼴 PT = c0 + R·μ·Q + K·Q² 를 Q = Hz·r 와 Q = FT 로 각각 맞춤 + 서로의 변수를 더했을 때 R² 증가
E2 같은 Hz 안 변동: (시간, Hz 단계) 묶음 안에서 ln PT, ln FT 를 묶음 평균에서 뺀 값끼리 상관·기울기
   — 압력이 실제 유량을 따른다면 기울기가 계통 곡선 탄성(d ln PT / d ln Q)에 가깝고, FT 흔들림이 측정 잡음뿐이면 0 에 가깝다
E3 같은 Hz 에서 회전당 유량이 바뀐 때: P2 펌프 교체(10-19) 앞뒤 Hz 단계별 FT/Hz·PT 변화와, FT 로 맞춘 식이 예상한 PT 변화
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LEEDY = HERE.parent
sys.path.insert(0, str(LEEDY / "pressure"))
import eval_pressure as ev  # noqa: E402

PUMPS = ev.PUMPS


def ols_r2(X, y):
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ coef
    return 1 - res @ res / np.sum((y - y.mean()) ** 2), coef


def e1(d):
    f = d[d.healthy]
    y, mu = f.PT.to_numpy(), f.mu_rel.to_numpy()
    qe, qm = f.Qe.to_numpy(), f.Qm.to_numpy()
    one = np.ones_like(y)
    Xh = np.c_[one, mu * qe, qe ** 2]
    Xf = np.c_[one, mu * qm, qm ** 2]
    r2h, _ = ols_r2(Xh, y)
    r2f, cf = ols_r2(Xf, y)
    r2b, _ = ols_r2(np.c_[Xh, mu * qm, qm ** 2], y)
    # 맞추지 않은 날로: 학습 건강일로 맞춰 보정 건강일 예측 RMSE
    tr, va = (f.split == "train").to_numpy(), (f.split == "val").to_numpy()
    out = {"E1_R2_Hz": r2h, "E1_R2_FT": r2f, "E1_R2_both": r2b,
           "E1_gain_FT_after_Hz": r2b - r2h, "E1_gain_Hz_after_FT": r2b - r2f}
    if tr.sum() > 200 and va.sum() > 200:
        for name, X in (("Hz", Xh), ("FT", Xf)):
            c = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
            out[f"E1_val_rmse_{name}"] = float(np.sqrt(np.mean((y[va] - X[va] @ c) ** 2)))
    return out, cf


def e2(d, cf):
    f = d[d.healthy].copy()
    f["g"] = f.t.dt.floor("h").astype(str) + "|" + f.Hz.round().astype(int).astype(str)
    n = f.groupby("g").PT.transform("size")
    f = f[n >= 20]
    lp, lf = np.log(f.PT), np.log(f.FT)
    dp = lp - lp.groupby(f.g).transform("mean")
    df = lf - lf.groupby(f.g).transform("mean")
    slope = float((dp * df).sum() / (df * df).sum())
    corr = float(np.corrcoef(dp, df)[0, 1])
    q, mu = float(f.Qm.median()), float(f.mu_rel.median())
    pt = cf[0] + cf[1] * mu * q + cf[2] * q * q
    elast = (cf[1] * mu * q + 2 * cf[2] * q * q) / pt          # 계통 곡선 탄성 d ln PT / d ln Q (FT 로 맞춘 식)
    return {"E2_groups": int(f.g.nunique()), "E2_cycles": len(f), "E2_corr": corr, "E2_slope": slope,
            "E2_curve_elasticity": float(elast), "E2_FT_cv_in_group_%": float(df.std() * 100),
            "E2_PT_cv_in_group_%": float(dp.std() * 100)}


def e3_p2(c):
    """P2 펌프 교체(10-19 06:12~06:34) 앞 2가동일 vs 뒤 2가동일, Hz 단계별."""
    d, b = ev.load_pump(c, "P2")
    pre = d[(d.t >= "2026-10-16 06:00") & (d.t < "2026-10-18 06:00")]
    post = d[(d.t >= "2026-10-19 07:00") & (d.t < "2026-10-21 06:00")]
    fit = d[d.healthy]
    cf = np.linalg.lstsq(np.c_[np.ones(len(fit)), fit.mu_rel * fit.Qm, fit.Qm ** 2], fit.PT, rcond=None)[0]
    rows = []
    for hz in sorted(set(pre.Hz.round()) & set(post.Hz.round())):
        a, z = pre[pre.Hz.round() == hz], post[post.Hz.round() == hz]
        if len(a) < 100 or len(z) < 100:
            continue
        mu = float(pd.concat([a, z]).mu_rel.median())
        qa, qz = a.FT.median() / 1000, z.FT.median() / 1000
        pa = cf[0] + cf[1] * mu * qa + cf[2] * qa * qa
        pz = cf[0] + cf[1] * mu * qz + cf[2] * qz * qz
        rows.append({"Hz": int(hz), "n_전": len(a), "n_후": len(z), "T_전": round(a.T_C.median(), 2), "T_후": round(z.T_C.median(), 2),
                     "FT/Hz 변화%": round((z.FT_Hz.median() / a.FT_Hz.median() - 1) * 100, 2),
                     "PT 전": a.PT.median(), "PT 후": z.PT.median(),
                     "PT 변화% 실측": round((z.PT.median() / a.PT.median() - 1) * 100, 2),
                     "PT 변화% FT식 예상": round((pz / pa - 1) * 100, 2), "PT 변화% Hz식 예상": 0.0,
                     "K 변화%": round((z.K.median() / a.K.median() - 1) * 100, 2)})
    return pd.DataFrame(rows)


def main():
    c = pd.read_pickle(ev.SRC)
    rows = []
    for p in PUMPS:
        d, b = ev.load_pump(c, p)
        o1, cf = e1(d)
        rows.append({"pump": p, "material": b["material"], "n_healthy": int(d.healthy.sum()), **o1, **e2(d, cf)})
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "e1_e2.csv", index=False, encoding="utf-8-sig")
    P2 = e3_p2(c)
    P2.to_csv(HERE / "e3_p2_교체.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(R.round(4).to_string(index=False))
    print(P2.to_string(index=False))


if __name__ == "__main__":
    main()
