"""P1 SV/Hz 대 시간 — 사이클(BuildUp 1 구간)마다 대표 SV · Hz (켜진 틱 최빈값).

    python model_review_1103/backend/leedytest/fthz/sv_hz_p1.py

입력: model_review_1103/cache/raw/pump/YYYY-MM-DD.csv (09-10 ~ 11-26, g_s_SV_P1 · Hz_Out_P1 · Pump_BuildUp_P1 · Pump_Run_P1)
  SV = g_s_SV_P1 (목표 유량 설정), Hz = Hz_Out_P1 (원시값). 8틱(약 4초) 미만 사이클은 뺀다.
출력: 05_P1_SV_Hz_시간.png, p1_sv_hz_cycles.csv (사이클별), p1_sv_hz_segments.csv (SV 별로 SV/Hz 값이 이어진 구간)
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[2] / "cache" / "raw" / "pump"
P = "P1"
COLS = ["Time", f"Pump_BuildUp_{P}", f"Hz_Out_{P}", f"g_s_SV_{P}", f"Pump_Run_{P}"]
EVENTS = [("P09 헤드 교체", "2026-09-27 09:00"), ("P10 I1 누수", "2026-09-29 11:00"), ("P11 P1 호스", "2026-10-05 14:10"),
          ("P12 오링·노즐", "2026-10-11 00:00")]


def mode(a):
    v, n = np.unique(a[np.isfinite(a)], return_counts=True)
    return v[np.argmax(n)] if len(v) else np.nan


def one_day(f):
    df = pd.read_csv(f, usecols=lambda c: c in COLS, encoding="utf-8-sig")
    df["Time"] = pd.to_datetime(df.Time, format="ISO8601")
    df = df.sort_values("Time").drop_duplicates("Time")
    bu = df[f"Pump_BuildUp_{P}"].fillna(0).to_numpy() > 0
    hz, sv, t = df[f"Hz_Out_{P}"].to_numpy(float), df[f"g_s_SV_{P}"].to_numpy(float), df.Time.to_numpy()
    edge = np.diff(np.r_[0, bu.astype(int), 0])
    rows = []
    for s, e in zip(np.where(edge == 1)[0], np.where(edge == -1)[0]):
        if e - s < 8:
            continue
        h, v = mode(hz[s:e]), mode(sv[s:e])
        if h > 0 and v > 0:
            rows.append((t[s], v, h, len(np.unique(hz[s:e]))))
    return rows


def main():
    files = sorted(RAW.glob("2026-*.csv"))
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(one_day, files))
    c = pd.DataFrame([r for d in res for r in d], columns=["t", "SV", "Hz", "n_hz_levels"])
    c["t"] = pd.to_datetime(c.t)
    c["SV_Hz"] = c.SV / c.Hz
    c.to_csv(HERE / "p1_sv_hz_cycles.csv", index=False, encoding="utf-8-sig")

    # SV 별로 SV/Hz 값(소수 4자리)이 이어진 구간
    seg = []
    for sv, g in c.sort_values("t").groupby("SV"):
        r = g.SV_Hz.round(4)
        blk = (r != r.shift()).cumsum()
        for _, b in g.groupby(blk):
            seg.append({"SV": sv, "SV_Hz": round(b.SV_Hz.iloc[0], 4), "Hz": b.Hz.mode().iloc[0], "시작": b.t.min(),
                        "끝": b.t.max(), "사이클": len(b)})
    S = pd.DataFrame(seg).sort_values(["SV", "시작"])
    S.to_csv(HERE / "p1_sv_hz_segments.csv", index=False, encoding="utf-8-sig")

    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    top = c.SV.value_counts().index[:7]
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
    fig, axes = plt.subplots(2, 1, figsize=(17, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    ax = axes[0]
    other = c[~c.SV.isin(top)]
    ax.scatter(other.t, other.SV_Hz, s=2, color="#c3c2b7", lw=0, rasterized=True, label="그 밖의 SV")
    for sv, col in zip(top, palette):
        g = c[c.SV == sv]
        ax.scatter(g.t, g.SV_Hz, s=3, color=col, lw=0, rasterized=True, label=f"SV {int(sv)} ({len(g):,})")
    ax.set_ylabel("SV / Hz (사이클 대표값)", fontsize=9)
    ax.legend(fontsize=8, frameon=False, ncol=4, markerscale=4, loc="upper left")
    ax = axes[1]
    d = c.groupby(c.t.dt.floor("D")).SV_Hz.agg(["median", "min", "max"])
    ax.fill_between(d.index + pd.Timedelta(hours=12), d["min"], d["max"], color="#b9d3f2", lw=0, label="하루 최소 ~ 최대")
    ax.plot(d.index + pd.Timedelta(hours=12), d["median"], color="#2a78d6", lw=1.5, marker="o", ms=2, label="하루 중앙값")
    ax.set_ylabel("SV / Hz (일별)", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    for a in axes:
        for name, tt in EVENTS:
            a.axvline(pd.Timestamp(tt), color="#52514e", lw=0.8, ls="--")
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.grid(axis="y", color="#ecebe7", lw=0.6)
        a.tick_params(labelsize=8)
    for name, tt in EVENTS:
        axes[0].text(pd.Timestamp(tt), 1.0, " " + name, transform=axes[0].get_xaxis_transform(), fontsize=7.5, va="top",
                     rotation=90, color="#52514e")
    fig.suptitle(f"P1 SV/Hz 대 시간 — 자동 사이클 {len(c):,}개 ({c.t.min():%m-%d} ~ {c.t.max():%m-%d}), 색 = SV 설정값 (사이클 많은 7개)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "05_P1_SV_Hz_시간.png", dpi=100)
    print(len(c), c.t.min(), c.t.max())
    print(c.SV_Hz.describe().round(5).to_string())
    print(S[S.사이클 >= 200].sort_values("시작").to_string(index=False))


if __name__ == "__main__":
    main()
