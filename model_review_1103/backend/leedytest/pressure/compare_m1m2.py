"""방법 1 (Q = SV) vs 방법 2 (Q = FT) — 식 P = A·Q² + B·μ(T)·Q + C.

    python model_review_1103/backend/leedytest/pressure/compare_m1m2.py

- m1  : Q = SV_class (운영 대표값 — 켜진 틱 전체의 SV 최빈값)
- m1s : Q = 대표 Hz 틱의 SV 최빈값 (PT 를 재는 단계와 같은 단계의 목표 유량). 원시 캐시 cache/raw/pump 에서
        (펌프, 사이클 시작 시각)으로 맞춰 붙인다. 맞는 사이클이 없으면 SV_class 를 쓴다.
- m2  : Q = FT (안정 구간 중앙값, 운영 대표값)
- ref : Q = Hz × r (지금 운영 기대 압력, 참고)
학습·평가: compare_4methods.py 와 같다 (운영 기준선 건강 사이클, _robust_lstsq, 일 단위 5겹 교차검증, 테스트 10-05 ~).
더 보는 것: |오차| > 10 bar 사이클 비율, 테스트에서 학습에 없던 Hz 단계(학습 20사이클 미만) 사이클의 RMSE.
출력: compare_m1m2.csv, 13_방법1_2_비교.png, data/pressure/sv_stable.pkl
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_pressure as ev  # noqa: E402

RAW = ev.LEEDY.parents[1] / "cache" / "raw" / "pump"
SVS = ev.LEEDY / "data" / "pressure" / "sv_stable.pkl"
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
METHODS = {"ref": "Qe", "m1": "Qs", "m1s": "Qs2", "m2": "Qm"}
KO = {"ref": "참고: 운영 (Q=Hz×r)", "m1": "방법 1 (Q=SV, 사이클 최빈값)", "m1s": "방법 1′ (Q=SV, 대표 Hz 틱)", "m2": "방법 2 (Q=FT)"}
COL = {"ref": "#a3a29d", "m1": "#b9d3f2", "m1s": "#2a78d6", "m2": "#eb6834"}


def mode(a):
    v, n = np.unique(a[np.isfinite(a)], return_counts=True)
    return v[np.argmax(n)] if len(v) else np.nan


def sv_day(f):
    cols = ["Time"] + [f"{k}_{p}" for p in ev.PUMPS for k in ("Pump_BuildUp", "Hz_Out", "g_s_SV")]
    df = pd.read_csv(f, usecols=lambda c: c in cols, encoding="utf-8-sig")
    df["Time"] = pd.to_datetime(df.Time, format="ISO8601")
    df = df.sort_values("Time").drop_duplicates("Time")
    t = df.Time.to_numpy()
    rows = []
    for p in ev.PUMPS:
        bu = df[f"Pump_BuildUp_{p}"].fillna(0).to_numpy() > 0
        hz, sv = df[f"Hz_Out_{p}"].to_numpy(float), df[f"g_s_SV_{p}"].to_numpy(float)
        edge = np.diff(np.r_[0, bu.astype(int), 0])
        for s, e in zip(np.where(edge == 1)[0], np.where(edge == -1)[0]):
            h = hz[s:e]
            hc = mode(h)
            rows.append((p, pd.Timestamp(t[s]), mode(sv[s:e][h == hc])))
    return rows


def build_sv_stable():
    files = [f for f in sorted(RAW.glob("2026-*.csv")) if f.stem <= "2026-11-19"]
    with ProcessPoolExecutor(14) as ex:
        res = list(ex.map(sv_day, files))
    s = pd.DataFrame([r for d in res for r in d], columns=["pump", "t", "SV_stable"])
    s.to_pickle(SVS)
    return s


def X(d, q):
    qq = d[q].to_numpy()
    return np.c_[np.ones_like(qq), d.mu_rel.to_numpy() * qq, qq ** 2]


def main():
    sv = pd.read_pickle(SVS) if SVS.exists() else build_sv_stable()
    sv["key"] = sv.pump + "|" + sv.t.dt.round("10ms").astype(str)
    svmap = sv.drop_duplicates("key").set_index("key").SV_stable
    c = pd.concat([pd.read_pickle(ev.SRC), pd.read_pickle(ev.LEEDY / "data" / "pressure" / "cycles_early.pkl")],
                  ignore_index=True).drop_duplicates(subset=["pump", "t_start"])
    rows = []
    for p in ev.PUMPS:
        d, b = ev.load_pump(c, p)
        d = d[d.SV_class > 0].copy()
        key = p + "|" + d.t.dt.round("10ms").astype(str)
        d["SV_stable"] = key.map(svmap).to_numpy()
        matched = float(d.SV_stable.notna().mean())
        d["SV_stable"] = d.SV_stable.fillna(d.SV_class)
        d["Qs"], d["Qs2"] = d.SV_class / 1000, d.SV_stable / 1000
        f, te = d[d.healthy], d[d.split == "test"]
        days = np.sort(f.day.unique())
        fid = f.day.map({x: i % 5 for i, x in enumerate(days)}).to_numpy()
        seen = set(k for k, v in f.Hz.round().value_counts().items() if v >= 20)
        new = ~te.Hz.round().isin(seen).to_numpy()
        y, yt = f.PT.to_numpy(), te.PT.to_numpy()
        for m, q in METHODS.items():
            Xf = X(f, q)
            coef, _ = ev.robust_lstsq(Xf, y)
            cv = np.full(len(f), np.nan)
            for i in range(5):
                tr = fid != i
                cc, _ = ev.robust_lstsq(Xf[tr], y[tr])
                cv[~tr] = Xf[~tr] @ cc
            et = X(te, q) @ coef
            r = {"pump": p, "material": b["material"], "method": m, "sv_matched": matched,
                 "sv_diff_cycles_%": float((f.SV_stable != f.SV_class).mean() * 100),
                 "coef_C": coef[0], "coef_B": coef[1], "coef_A": coef[2],
                 "fit_rmse_bar": float(np.sqrt(np.mean((y - Xf @ coef) ** 2))),
                 "cv_rmse_bar": float(np.sqrt(np.mean((y - cv) ** 2))), "cv_spread_%": ev.spread(y / cv) * 100,
                 "cv_big_err_%": float((np.abs(y - cv) > 10).mean() * 100),
                 "fit_temp_slope_%/C": ev.temp_slope(f, y / (Xf @ coef)),
                 "test_rmse_bar": float(np.sqrt(np.mean((yt - et) ** 2))),
                 "test_new_level_cycles": int(new.sum()),
                 "test_new_level_rmse_bar": float(np.sqrt(np.mean((yt[new] - et[new]) ** 2))) if new.any() else np.nan,
                 "test_seen_level_rmse_bar": float(np.sqrt(np.mean((yt[~new] - et[~new]) ** 2)))}
            r["cv_hz_range_%p"], _ = ev.hz_level_range(f, y / cv, 200)
            r["test_daily_hz_range_%p"], _ = ev.daily_hz_range(te, yt / et)
            rows.append(r)
        print(p, f"SV 맞춤 {matched:.1%}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "compare_m1m2.csv", index=False, encoding="utf-8-sig")

    mets = [("cv_rmse_bar", "교차검증 RMSE (bar)"), ("cv_spread_%", "교차검증 비율 퍼짐 (%)"),
            ("cv_hz_range_%p", "교차검증 Hz 단계 사이 편향 (%p)"), ("cv_big_err_%", "교차검증 |오차| > 10 bar 사이클 비율 (%)"),
            ("test_daily_hz_range_%p", "테스트 하루 안 Hz 단계 사이 편향 (%p)"),
            ("test_new_level_rmse_bar", "테스트 — 학습에 없던 Hz 단계 사이클 RMSE (bar)")]
    fig, axes = plt.subplots(len(mets), 1, figsize=(15, 2.5 * len(mets)), sharex=True)
    x = np.arange(len(ev.PUMPS))
    for ax, (mt, title) in zip(axes, mets):
        for k, m in enumerate(METHODS):
            v = R[R.method == m].set_index("pump").reindex(ev.PUMPS)[mt]
            ax.bar(x + (k - 1.5) * 0.2, v, 0.19, color=COL[m], label=KO[m], zorder=2)
        ax.set_title(title, loc="left", fontsize=9.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#ecebe7", lw=0.6)
    axes[0].legend(fontsize=8, frameon=False, ncol=4, loc="upper left")
    axes[-1].set_xticks(x, [f"{p}\n{R[R.pump == p].material.iloc[0]}" for p in ev.PUMPS], fontsize=9)
    fig.suptitle("방법 1 (Q = SV) vs 방법 2 (Q = FT) — P = A·Q² + B·μ·Q + C, 같은 학습 데이터 (막대 낮을수록 좋음)", x=0.01, ha="left",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "13_방법1_2_비교.png", dpi=100)

    pd.set_option("display.width", 260)
    for mt in ["cv_rmse_bar", "cv_spread_%", "cv_hz_range_%p", "cv_big_err_%", "fit_temp_slope_%/C", "test_daily_hz_range_%p",
               "test_new_level_rmse_bar", "test_seen_level_rmse_bar"]:
        print("\n==", mt)
        print(R.pivot(index="pump", columns="method", values=mt).reindex(ev.PUMPS)[list(METHODS)].round(3).to_string())
    print(R[R.method == "m1s"][["pump", "sv_matched", "sv_diff_cycles_%", "test_new_level_cycles"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
