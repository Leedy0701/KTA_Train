"""기대 압력 식 비교 — 기존 PT = c0 + R·μQ + K·Q²  vs  새 식 PT = A·Q² + B·Q + C + D·μQ (ISO 는 D = 0).

    python model_review_1103/backend/leedytest/pressure/eval_pressure.py

입력: leedytest/data/pressure/cycles.pkl (build_cycles.py — 운영 전처리 그대로 만든 14대 사이클)
기준선: backend/models/pump_cycle/baseline/<펌프>.json (r, pt_coef, 주된 안정 출처, 압력 기준선 건강일·기준 수준)

맞추는 데이터 — 운영 기준선(HDI_MODEL/baseline/make_baselines.py)과 같은 규칙
- 알람·정지·수집 간격 사이클 제외(flag_any), FT·Hz > 0, 펌프의 주된 안정 출처(steady_src)만
- 09-27(EXCLUDE_DAYS)·P7 유량계 구간(09-16 21:30 ~ 09-17 11:30) 제외, 10-05(테스트 시작) 전만
- 건강 사이클: 기준선 JSON pt_fit 의 건강일 ∩ 시간별 K(같은 SV 클래스 중앙값 대비 %)가 level_pct ± 5% 안
- 방법: _robust_lstsq (최소제곱 → 상대잔차 5·MAD 밖 제거 → 다시 최소제곱), 운영과 같은 함수
- 데이터가 09-14 07:00 부터라 운영 기준선(09-10 ~)의 앞 4일은 없다

Q: "Qe" = Hz × r (운영 r_phys 와 같은 기대 유량), "Qm" = 실측 FT. 계수는 q = Q/1000 단위로 맞춘다.
비율 = 실측 PT / 기대 PT (운영 r_phys 와 같은 정의)

출력: leedytest/pressure/ — 표 CSV, 그림 PNG, README.md
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LEEDY = HERE.parent
BASE_DIR = LEEDY.parent / "models" / "pump_cycle" / "baseline"
SRC = LEEDY / "data" / "pressure" / "cycles.pkl"
PUMPS = ["P1", "I1", "P2", "I2", "P3", "I3", "P4", "I4", "P5", "I5", "P6", "I6", "P7", "I7"]
VAL_START, TEST_START = pd.Timestamp("2026-09-28"), pd.Timestamp("2026-10-05")
EXCLUDE_DAYS = [pd.Timestamp("2026-09-27")]
EVENTS = [("P7", "2026-09-16 21:30", "2026-09-17 11:30")]
HOUR_BAND = 5.0
N_BOOT = 200


def robust_lstsq(X, y, k=5.0, floor=0.005):
    """HDI_MODEL/new_pump_preprocessor._robust_lstsq 그대로."""
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    rel = y / (X @ coef) - 1.0
    mad = np.median(np.abs(rel - np.median(rel))) * 1.4826
    keep = np.abs(rel - np.median(rel)) <= max(k * mad, floor)
    return np.linalg.lstsq(X[keep], y[keep], rcond=None)[0], keep


#: 식 이름 → (설명, 설계 행렬)
FORMS = {
    "old": ("기존 c0 + R·μQ + K·Q²", lambda q, mu: np.c_[np.ones_like(q), mu * q, q ** 2]),
    "new": ("새 식 C + B·Q + D·μQ + A·Q²", lambda q, mu: np.c_[np.ones_like(q), q, mu * q, q ** 2]),
    "new_iso": ("새 식 (D=0) C + B·Q + A·Q²", lambda q, mu: np.c_[np.ones_like(q), q, q ** 2]),
}
COEF_NAMES = {"old": ["c0", "R", "K"], "new": ["C", "B", "D", "A"], "new_iso": ["C", "B", "A"]}


def spread(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def load_pump(c, p):
    b = json.load(open(BASE_DIR / f"{p}.json", encoding="utf-8"))
    fo = b["fitted_on"]
    d = c[(c.pump == p) & ~c.flag_any.astype(bool)].dropna(subset=["FT", "PT", "Hz", "mu_rel"]).copy()
    d = d[(d.FT > 0) & (d.Hz > 0) & (d.steady_src == fo["steady_src"])]
    d["t"] = pd.to_datetime(d.t_start)
    d["day"] = d.t.dt.normalize()
    ex = d.day.isin(EXCLUDE_DAYS)
    for pp, a, e in EVENTS:
        if pp == p:
            ex |= (d.t >= a) & (d.t < e)
    d = d[~ex]
    d["split"] = np.where(d.t >= TEST_START, "test", np.where(d.t >= VAL_START, "val", "train"))
    # 건강 사이클 (make_baselines.healthy_from_fitted) — 후보 = 테스트 전
    cand = d[d.split != "test"]
    k = (cand.K / cand.SV_class.map(cand.groupby("SV_class").K.median()) - 1) * 100
    hourly = k.groupby(cand.t.dt.floor("h")).transform("median")
    pf = fo["pt_fit"]
    ok = cand.day.isin(pd.to_datetime(pf["healthy_days"])) & ((hourly - pf["level_pct"]).abs() <= HOUR_BAND)
    d["healthy"] = False
    d.loc[ok[ok].index, "healthy"] = True
    d["Qe"] = d.Hz * b["r"] / 1000.0
    d["Qm"] = d.FT / 1000.0
    return d, b


def ops_expected(d, b):
    c = b["pt_coef"]
    fte = d.Hz.to_numpy() * b["r"]
    return c[0] + c[1] * d.mu_rel.to_numpy() * fte + c[2] * fte ** 2


def hz_level_range(d, ratio, min_n):
    m = pd.Series(ratio, index=d.index).groupby(d.Hz.round()).agg(["median", "size"])
    m = m[m["size"] >= min_n]["median"]
    return (m.max() - m.min()) * 100 if len(m) >= 2 else np.nan, m


def daily_hz_range(d, ratio, min_n=50):
    """테스트 구간 하루 안에서 Hz 단계 사이 중앙 비율 차이 (%p) 의 중앙값 — 날짜 사이 수준 변화(계단)에 안 끌린다."""
    s = pd.DataFrame({"day": d.day, "hz": d.Hz.round(), "r": ratio})
    g = s.groupby(["day", "hz"]).r.agg(["median", "size"])
    g = g[g["size"] >= min_n]["median"]
    rng = g.groupby(level=0).agg(lambda x: (x.max() - x.min()) * 100 if len(x) >= 2 else np.nan).dropna()
    return float(rng.median()) if len(rng) else np.nan, int(len(rng))


def temp_slope(d, ratio):
    """비율(%) 의 온도 기울기 %/℃ — 로버스트 직선."""
    x = d.T_C.to_numpy() - 22.0
    y = (ratio - 1) * 100
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 100 or np.ptp(x[ok]) < 0.5:
        return np.nan
    coef, _ = robust_lstsq(np.c_[np.ones(ok.sum()), x[ok]], y[ok] + 100.0)   # +100: 상대잔차 계산이 0 근처에서 깨지지 않게
    return float(coef[1])


def metrics(d, pt, exp):
    ratio = pt / exp
    res = pt - exp
    sst = np.sum((pt - pt.mean()) ** 2)
    return {"n": int(len(d)), "bias_%": float((np.median(ratio) - 1) * 100), "spread_%": spread(ratio) * 100,
            "rmse_bar": float(np.sqrt(np.mean(res ** 2))), "r2": float(1 - np.sum(res ** 2) / sst) if sst > 0 else np.nan}


def evaluate(d, b, form, qcol):
    """맞추기 · 평가. 반환 (지표 dict, 계수, 전체 사이클 비율)."""
    fit = d[d.healthy]
    Xf = FORMS[form][1](fit[qcol].to_numpy(), fit.mu_rel.to_numpy())
    coef, keep = robust_lstsq(Xf, fit.PT.to_numpy())
    X = FORMS[form][1](d[qcol].to_numpy(), d.mu_rel.to_numpy())
    exp = X @ coef
    ratio = d.PT.to_numpy() / exp
    out = {}
    h = d.healthy.to_numpy()
    out.update({f"fit_{k}": v for k, v in metrics(fit, fit.PT.to_numpy(), exp[h]).items()})
    out["fit_hz_range_%p"], _ = hz_level_range(fit, ratio[h], 200)
    out["fit_temp_slope_%/C"] = temp_slope(fit, ratio[h])
    out["fit_T_range_C"] = float(np.ptp(fit.T_C.quantile([0.01, 0.99])))
    # 맞추지 않은 구간: 학습(~09-27) 건강 사이클로 맞춰 보정(09-28~10-04) 건강 사이클 예측
    tr, va = d[d.healthy & (d.split == "train")], d[d.healthy & (d.split == "val")]
    if len(tr) > 200 and len(va) > 200:
        c2, _ = robust_lstsq(FORMS[form][1](tr[qcol].to_numpy(), tr.mu_rel.to_numpy()), tr.PT.to_numpy())
        e2 = FORMS[form][1](va[qcol].to_numpy(), va.mu_rel.to_numpy()) @ c2
        out.update({f"val_{k}": v for k, v in metrics(va, va.PT.to_numpy(), e2).items()})
        out["val_hz_range_%p"], _ = hz_level_range(va, va.PT.to_numpy() / e2, 200)
    te = (d.split == "test").to_numpy()
    out["test_bias_%"] = float((np.median(ratio[te]) - 1) * 100) if te.any() else np.nan
    out["test_daily_hz_range_%p"], out["test_days_with_2hz"] = daily_hz_range(d[te], ratio[te])
    # 계수 안정성 — 건강일 단위 부트스트랩
    days = fit.day.unique()
    rng = np.random.default_rng(0)
    boots = []
    groups = {dd: np.where(fit.day.to_numpy() == dd)[0] for dd in days}
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[dd] for dd in rng.choice(days, len(days))])
        cb, _ = robust_lstsq(Xf[idx], fit.PT.to_numpy()[idx])
        boots.append(cb)
    boots = np.array(boots)
    out["coef"] = dict(zip(COEF_NAMES[form], coef.tolist()))
    out["coef_cv"] = {n: float(np.std(boots[:, i]) / abs(np.mean(boots[:, i]))) if np.mean(boots[:, i]) != 0 else np.nan
                      for i, n in enumerate(COEF_NAMES[form])}
    cols = Xf[:, 1:] / np.linalg.norm(Xf[:, 1:], axis=0)
    out["cond"] = float(np.linalg.cond(np.c_[Xf[:, :1] / np.linalg.norm(Xf[:, :1]), cols]))
    if form == "new":
        out["corr_B_D_boot"] = float(np.corrcoef(boots[:, 1], boots[:, 2])[0, 1])
        out["corr_Q_muQ"] = float(np.corrcoef(Xf[:, 1], Xf[:, 2])[0, 1])
    out["n_fit_outliers"] = int((~keep).sum())
    return out, coef, ratio, boots


def main():
    c = pd.read_pickle(SRC)
    rows, ratios, boots_all, hz_tables = [], {}, {}, []
    for p in PUMPS:
        d, b = load_pump(c, p)
        mat = b["material"]
        forms = ["old", "new"] if mat == "POL" else ["old", "new_iso"]
        # 운영 계수 그대로 (참고) — 운영 r_phys 와 같은지 확인
        ops = ops_expected(d, b)
        r_ops = d.PT.to_numpy() / ops
        check = float(np.nanmax(np.abs(r_ops - d.r_phys.to_numpy())))
        h = d.healthy.to_numpy()
        row = {"pump": p, "material": mat, "form": "ops", "Q": "Qe", "steady_src": b["fitted_on"]["steady_src"],
               "n_healthy": int(h.sum()), "n_all": len(d), "ops_rphys_check": check}
        row.update({f"fit_{k}": v for k, v in metrics(d[h], d.PT.to_numpy()[h], ops[h]).items()})
        row["fit_hz_range_%p"], _ = hz_level_range(d[h], r_ops[h], 200)
        row["fit_temp_slope_%/C"] = temp_slope(d[h], r_ops[h])
        te = (d.split == "test").to_numpy()
        row["test_bias_%"] = float((np.median(r_ops[te]) - 1) * 100)
        row["test_daily_hz_range_%p"], row["test_days_with_2hz"] = daily_hz_range(d[te], r_ops[te])
        rows.append(row)
        ratios[(p, "ops", "Qe")] = r_ops
        for form in forms:
            for q in ["Qe", "Qm"]:
                out, coef, ratio, boots = evaluate(d, b, form, q)
                rows.append({"pump": p, "material": mat, "form": form, "Q": q, "steady_src": b["fitted_on"]["steady_src"],
                             "n_healthy": int(h.sum()), "n_all": len(d),
                             **{k: v for k, v in out.items() if k not in ("coef", "coef_cv")},
                             **{f"coef_{k}": v for k, v in out["coef"].items()},
                             **{f"cv_{k}": v for k, v in out["coef_cv"].items()}})
                ratios[(p, form, q)] = ratio
                boots_all[(p, form, q)] = boots
        # 건강 사이클 Hz 단계별 중앙 비율
        for key in [(p, "old", "Qe"), (p, forms[1], "Qe"), (p, "old", "Qm"), (p, forms[1], "Qm")]:
            _, m = hz_level_range(d[h], ratios[key][h], 200)
            for hz, v in m.items():
                hz_tables.append({"pump": p, "form": key[1], "Q": key[2], "Hz": hz, "ratio_med": v})
        d[["t", "day", "Hz", "T_C", "PT", "split", "healthy"]].assign(
            **{f"r_{k[1]}_{k[2]}": ratios[k] for k in ratios if k[0] == p}).to_pickle(LEEDY / "data" / "pressure" / f"ratio_{p}.pkl")
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "eval_all.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(hz_tables).to_csv(HERE / "hz_level_bias.csv", index=False, encoding="utf-8-sig")
    pd.to_pickle(boots_all, LEEDY / "data" / "pressure" / "boots.pkl")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    show = ["pump", "form", "Q", "n_healthy", "fit_spread_%", "fit_rmse_bar", "fit_r2", "fit_hz_range_%p",
            "fit_temp_slope_%/C", "val_spread_%", "val_bias_%", "val_hz_range_%p", "test_bias_%", "test_daily_hz_range_%p",
            "cond", "corr_B_D_boot"]
    print(R[show].round(3).to_string(index=False))
    print("운영 계수 비율 = 운영 r_phys 확인 (최대 차이):", R[R.form == "ops"].ops_rphys_check.max())


if __name__ == "__main__":
    main()
