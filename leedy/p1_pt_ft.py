"""P1 펌프 사이클별 PT/FT, PT/FT² 그래프 (10-01 ~ 11-15).

사이클 = Pump_BuildUp_P1 > 0 이 이어진 구간 (증압·토출).
- 표본 정리: PT 65535(센서 포화·통신 오류), PT ≤ 0, FT ≤ 0 은 버린다.
  상승 초기 과도 구간을 빼려고 각 사이클의 첫 2표본(약 1초)은 쓰지 않는다.
- 사이클 값: 남은 표본의 PT 중앙값 / FT 중앙값 (표본 3개 미만 사이클은 버림).
- 이상치: 사이클 순서로 201개 이동 중앙값 ± 4 × 1.4826 × 이동 MAD 밖이면 제거 (Hampel).
  고정 기준(전체 분위수)이 아니라 이동 기준이라 기간에 따른 수준 변화는 남는다.

사용: python p1_pt_ft.py [--pump P1] [--start 2026-10-01] [--end 2026-11-15] -o figs
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sweep_split import RAW_DIRS

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
BLUE, INK, MUTED, GRID = "#2a78d6", "#1f1f1e", "#6b6a66", "#e6e5e1"


def load_cycles(pump, start, end):
    files = {}
    for d in RAW_DIRS:
        for f in sorted(d.glob("????-??-??.csv")):
            files.setdefault(f.stem, f)
    days = pd.date_range(start, end).strftime("%Y-%m-%d")
    bu, ft, pt = f"Pump_BuildUp_{pump}", f"Scale_Out___FT_{pump}", f"Scale_Out___PT_{pump}"
    rows, n_bad = [], 0
    for day in days:
        if day not in files:
            print("없음", day)
            continue
        df = pd.read_csv(files[day], usecols=["Time", bu, ft, pt], encoding="utf-8-sig")
        df["Time"] = pd.to_datetime(df["Time"], format="ISO8601")
        on = (df[bu] > 0).astype(int)
        df["cyc"] = (on.diff().fillna(on.iloc[0]) == 1).cumsum()
        df = df[on == 1]
        df["k"] = df.groupby("cyc").cumcount()
        df = df[df["k"] >= 2]
        bad = (df[pt] >= 65535) | (df[pt] <= 0) | (df[ft] <= 0) | df[[pt, ft]].isna().any(axis=1)
        n_bad += int(bad.sum())
        g = df[~bad].groupby("cyc").agg(ts=("Time", "first"), pt=(pt, "median"), ft=(ft, "median"), n=(pt, "size"))
        rows.append(g[g["n"] >= 3])
        print(day, len(g), flush=True)
    out = pd.concat(rows, ignore_index=True)
    out["pt_ft"] = out["pt"] / out["ft"]
    out["pt_ft2"] = out["pt"] / out["ft"] ** 2
    return out, n_bad


def hampel(s, win=201, k=4.0):
    med = s.rolling(win, center=True, min_periods=25).median()
    mad = (s - med).abs().rolling(win, center=True, min_periods=25).median() * 1.4826
    return (s - med).abs() <= k * mad.clip(lower=1e-12)


def plot(cyc, col, scale, ylabel, title, path):
    d = cyc[cyc[f"ok_{col}"]]
    y = d[col] * scale
    g = y.groupby(d["ts"].dt.normalize())
    daily = g.median()[g.size() >= 500]   # 사이클 500 미만인 날(비가동일: 10-11 2개, 11-07 28개)은 중앙값 선에서 뺀다
    fig, ax = plt.subplots(figsize=(13, 4.8), dpi=130)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.scatter(d["ts"], y, s=2, color=BLUE, alpha=0.15, linewidths=0, label="사이클")
    ax.plot(daily.index + pd.Timedelta(hours=12), daily.values, color=INK, lw=2, marker="o", ms=4, label="일 중앙값")
    lo, hi = np.percentile(y, [0.5, 99.5])
    pad = (hi - lo) * 0.08
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_title(title, loc="left", fontsize=13, color=INK)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)
    leg = ax.legend(loc="upper left", frameon=False, markerscale=4)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pump", default="P1")
    ap.add_argument("--start", default="2026-10-01")
    ap.add_argument("--end", default="2026-11-15")
    ap.add_argument("-o", "--out-dir", default="figs")
    a = ap.parse_args()
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)

    cyc, n_bad = load_cycles(a.pump, a.start, a.end)
    cyc = cyc.sort_values("ts").reset_index(drop=True)
    for col in ("pt_ft", "pt_ft2"):
        cyc[f"ok_{col}"] = hampel(cyc[col])
    cyc.to_csv(od / f"{a.pump}_pt_ft_cycles.csv", index=False, encoding="utf-8-sig")
    print(f"사이클 {len(cyc)} | 버린 표본 {n_bad} | 이상치 제거 PT/FT {(~cyc.ok_pt_ft).sum()} "
          f"PT/FT² {(~cyc.ok_pt_ft2).sum()}")

    rng = f"{a.start[5:]} ~ {a.end[5:]}"
    plot(cyc, "pt_ft", 1, "PT / FT (원시 단위)", f"{a.pump} PT/FT — 사이클별 ({rng}, 이상치 제거)",
         od / f"{a.pump}_pt_over_ft.png")
    plot(cyc, "pt_ft2", 1e6, "PT / FT² × 1e6 (원시 단위)", f"{a.pump} PT/FT² — 사이클별 ({rng}, 이상치 제거)",
         od / f"{a.pump}_pt_over_ft2.png")


if __name__ == "__main__":
    main()
