"""01_FT_Hz_곡선.png 를 사이클 FT 최댓값으로 다시 그린다 — P1~P4 (POL).

    python model_review_1103/backend/leedytest/fthz/fthz_max.py

eval_fthz.py 와 같은 사이클(같은 필터·구간·Hz 단계)인데, 사이클 FT 만 바꾼다.
- 원래: FT = 안정 틱(대표 Hz 틱 중 앞 5틱 뺀 것, 사출 틱 제외) 중앙값 (pump_preprocess.cycle_features)
- 여기: FT = 사이클 켜짐 틱(t_start ~ t_end, BuildUp=1) 전부의 최댓값. 원시 FT 는 운영 전처리처럼 앞 값으로 채운다.
FT/Hz = FT 최댓값 ÷ 대표 Hz(최빈). 운영 곡선·상수 r 은 원래(중앙값 기준) 기준선 그대로.
입력: data/pressure/cycles.pkl, data/pump_raw/YYYY-MM-DD.csv
출력: 01_FT_Hz_곡선_최댓값.png, data/pressure/ft_max_P1-P4.pkl (사이클 index → FT_max)
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import eval_fthz as ev  # noqa: E402

RAW = ev.LEEDY / "data" / "pump_raw"
CACHE = ev.LEEDY / "data" / "pressure" / "ft_max_P1-P4.pkl"


def day_max(args):
    path, cyc = args
    cols = ["Time"] + [f"Scale_Out___FT_{p}" for p in ev.PUMPS]
    df = pd.read_csv(path, usecols=lambda c: c in cols, encoding="utf-8-sig")
    t = pd.to_datetime(df.Time, format="ISO8601").to_numpy()
    out = []
    for p, g in cyc.groupby("pump"):
        ft = df[f"Scale_Out___FT_{p}"].ffill().to_numpy(float)
        s = np.searchsorted(t, g.t_start.to_numpy(), "left")
        e = np.searchsorted(t, g.t_end.to_numpy(), "right")
        for i, a, b in zip(g.index, s, e):
            out.append((i, np.nanmax(ft[a:b]) if b > a else np.nan))
    return out


def ft_max(c):
    if CACHE.exists():
        s = pd.read_pickle(CACHE)
        if s.index.isin(c.index).all() and c.index.isin(s.index).all():
            return s
    c = c[["pump", "t_start", "t_end"]].copy()
    c["date"] = pd.to_datetime(c.t_start).dt.strftime("%Y-%m-%d")
    jobs = [(RAW / f"{d}.csv", g) for d, g in c.groupby("date") if (RAW / f"{d}.csv").exists()]
    with ProcessPoolExecutor(14) as ex:
        res = list(ex.map(day_max, jobs))
    s = pd.Series(dict(r for d in res for r in d), name="FT_max").reindex(c.index)
    s.to_pickle(CACHE)
    return s


def main():
    c = pd.read_pickle(ev.SRC)
    c = c[c.pump.isin(ev.PUMPS)]
    c["FT_max"] = ft_max(c)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for ax, p in zip(axes.flat, ev.PUMPS):
        d, b = ev.load(c, p)
        lo, hi = d[~d.test].Hz.quantile(0.005), d[~d.test].Hz.quantile(0.995)
        d["FT_Hz_max"] = d.FT_max / d.Hz
        print(f"{p}: 사이클 {len(d):,}, FT_max 없음 {d.FT_max.isna().sum()}, "
              f"최댓값/중앙값 중앙 {np.nanmedian(d.FT_max / d.FT):.4f} (25~75% "
              f"{np.nanquantile(d.FT_max / d.FT, 0.25):.4f}~{np.nanquantile(d.FT_max / d.FT, 0.75):.4f})")
        for part, mk, col in ((False, "o", "#52514e"), (True, "s", "#eb6834")):
            x = d[d.test == part]
            g = x.groupby("hz").FT_Hz_max.agg(["median", "size", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
            g.columns = ["med", "n", "q1", "q3"]
            g = g[g.n >= ev.MIN_LEVEL]
            ax.errorbar(g.index, g.med, yerr=[g.med - g.q1, g.q3 - g.med], fmt=mk, ms=5, color=col, ecolor=col,
                        mfc=col if not part else "white", zorder=4,
                        label="맞춘 구간 (~10-04) Hz 단계 중앙값" if not part else "테스트 (10-05~) Hz 단계 중앙값")
        allhz = d.groupby("hz").size()
        allhz = allhz[allhz >= ev.MIN_LEVEL].index
        grid = np.linspace(min(allhz.min(), lo) * 0.97, max(allhz.max(), hi) * 1.03, 300)
        mu = np.full_like(grid, float(d[~d.test].mu_rel.median()))
        k = b["pump_coef"]
        ops = k[0] + k[1] * grid / 1000 + k[2] * (grid / 1000) ** 2 + k[3] * (mu - 1)
        inside = (grid >= lo) & (grid <= hi)
        ax.plot(grid[inside], ops[inside], color=ev.COL["ops"], lw=2.2, zorder=3, label="운영 2차식 (중앙값 기준)")
        ax.plot(grid, ops, color=ev.COL["ops"], lw=1, ls="--", zorder=3)
        ax.axhline(b["r"], color=ev.COL["const"], lw=1.2, ls=":", label=f"상수 r = {b['r']:.4f}")
        ax.axvspan(lo, hi, color="#f3f2ee", lw=0, zorder=0)
        ax.set_title(f"{p} · 맞춘 구간 Hz {lo:.0f}~{hi:.0f} (회색 띠)", fontsize=10, color=ev.INK, loc="left")
        ax.set_xlabel("Hz 지령", fontsize=8, color=ev.MUTED)
        ax.set_ylabel("FT 최댓값 / Hz", fontsize=8, color=ev.MUTED)
        ev.style(ax)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="best")
    fig.suptitle("회전당 유량 (사이클 FT 최댓값 ÷ 대표 Hz) — Hz 단계별 실측 중앙값(막대 25~75%)과 운영 기준선 곡선 "
                 "(점선 = 맞춘 범위 밖, 탱크 온도 중앙값의 μ)", x=0.01, ha="left", fontsize=11, color=ev.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(ev.HERE / "01_FT_Hz_곡선_최댓값.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
