"""I7 다단 사이클 그림 — 틱 단위 Hz · SV · FT · PT, 모델이 FT 대표값에 쓰는 틱, 단계 변화 뒤 FT 지연.

    python model_review_1103/backend/leedytest/pressure/i7_multistep_plot.py [YYYY-MM-DD]

입력: model_review_1103/cache/raw/pump/<날짜>.csv (기본 2026-09-29). 사출 신호는 원시 캐시에 없어 사출 틱은 빼지 않았다
      (I7 의 주된 안정 출처는 shot — 운영도 사출 중 안정 틱을 쓴다).
'안정 구간' = 대표 Hz(켜진 틱 최빈값) 틱 중 앞 5틱을 뺀 틱 (pump_preprocess.cycle_features 와 같은 규칙).
출력: 15_I7_다단사이클.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[2] / "cache" / "raw" / "pump"      # model_review_1103/cache/raw/pump
P = "I7"
DAY = sys.argv[1] if len(sys.argv) > 1 else "2026-09-29"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#ecebe7"
C_HZ, C_FT, C_SV, C_PT, C_ST = "#6250d6", "#eb6834", "#0b0b0b", "#2a78d6", "#fbe3c8"
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def mode(a):
    v, n = np.unique(a[np.isfinite(a)], return_counts=True)
    return v[np.argmax(n)]


def load():
    cols = ["Time", f"Pump_BuildUp_{P}", f"Hz_Out_{P}", f"Scale_Out___FT_{P}", f"Scale_Out___PT_{P}", f"g_s_SV_{P}"]
    df = pd.read_csv(RAW / f"{DAY}.csv", usecols=lambda c: c in cols, encoding="utf-8-sig")
    df["Time"] = pd.to_datetime(df.Time, format="ISO8601")
    df = df.sort_values("Time").drop_duplicates("Time").reset_index(drop=True)
    df.columns = ["Time" if c == "Time" else c.split("_")[0] if c.startswith("Pump") else c for c in df.columns]
    return df.rename(columns={f"Pump_BuildUp_{P}": "BU", "Pump": "BU", f"Hz_Out_{P}": "Hz", f"Scale_Out___FT_{P}": "FT",
                              f"Scale_Out___PT_{P}": "PT", f"g_s_SV_{P}": "SV"})


def cycles(df):
    bu = df.BU.fillna(0).to_numpy() > 0
    edge = np.diff(np.r_[0, bu.astype(int), 0])
    return list(zip(np.where(edge == 1)[0], np.where(edge == -1)[0]))


def draw_cycle(axes, df, s, e, title):
    seg = df.iloc[max(s - 3, 0):e + 4].copy()
    t0 = df.Time.iloc[s]
    seg["t"] = (seg.Time - t0).dt.total_seconds()
    cyc = df.iloc[s:e]
    hz_c = mode(cyc.Hz.to_numpy())
    idx = np.where(cyc.Hz.to_numpy() == hz_c)[0]
    stable = cyc.iloc[idx[5:]]
    st_t = (stable.Time - t0).dt.total_seconds()
    ft_med, sv_c = float(np.median(stable.FT)), mode(cyc.SV.to_numpy())
    ax_hz, ax_ft, ax_pt = axes
    for ax in axes:
        for tt in st_t:
            ax.axvspan(tt - 0.25, tt + 0.25, color=C_ST, lw=0, zorder=0)
        ax.axvspan(seg.t.min(), 0, color="#f3f2ee", lw=0, zorder=0)
        ax.axvspan((df.Time.iloc[e - 1] - t0).total_seconds(), seg.t.max(), color="#f3f2ee", lw=0, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.tick_params(labelsize=8, colors=MUTED)
    ax_hz.step(seg.t, seg.Hz, where="post", color=C_HZ, lw=2)
    ax_hz.set_ylabel("Hz 지령", fontsize=9, color=MUTED)
    ax_hz.set_title(title, loc="left", fontsize=10, color=INK)
    ax_ft.step(seg.t, seg.SV, where="post", color=C_SV, lw=1.2, ls="--", label="SV (목표 유량)")
    ax_ft.step(seg.t, seg.FT, where="post", color=C_FT, lw=2, label="실측 FT")
    new = np.r_[True, seg.FT.to_numpy()[1:] != seg.FT.to_numpy()[:-1]]
    ax_ft.scatter(seg.t[new], seg.FT[new], s=16, color=C_FT, zorder=4, label="FT 새 값이 기록된 틱")
    ax_ft.axhline(ft_med, color=C_FT, lw=1, ls=":")
    ax_ft.axhline(sv_c, color=C_SV, lw=1, ls=":")
    ax_ft.text(seg.t.max(), ft_med, f" FT 대표값 {ft_med:.0f}", color=INK, fontsize=8, va="bottom", ha="right")
    ax_ft.text(seg.t.max(), sv_c, f" SV {sv_c:.0f}  (FT/SV {ft_med / sv_c:.3f})", color=INK, fontsize=8, va="top", ha="right")
    ax_ft.set_ylabel("유량", fontsize=9, color=MUTED)
    ax_pt.step(seg.t, seg.PT, where="post", color=C_PT, lw=2)
    ax_pt.set_ylabel("PT (bar)", fontsize=9, color=MUTED)
    ax_pt.set_xlabel("켜진 순간부터 초 (회색 = 꺼진 구간, 주황 띠 = 모델이 FT 대표값에 쓰는 틱)", fontsize=8.5, color=MUTED)
    return ax_ft


def aligned(df, ax_ft, ax_pt):
    """하루 동안 켜진 구간 안에서 Hz 가 5550 → 4081 로 내려간 순간을 0 초로 겹친다."""
    hz, ft, pt, bu = df.Hz.to_numpy(), df.FT.to_numpy(float), df.PT.to_numpy(float), df.BU.fillna(0).to_numpy() > 0
    t = (df.Time - df.Time.iloc[0]).dt.total_seconds().to_numpy()
    steps = [i for i in range(1, len(df)) if bu[i] and bu[i - 1] and round(hz[i - 1]) == 5550 and round(hz[i]) == 4081]
    grid = np.arange(-1.5, 3.01, 0.25)
    F, Q = [], []
    for i in steps:
        tt = t - t[i]
        w = (tt >= -2) & (tt <= 3.5)
        if not bu[w].all():
            continue
        F.append(np.interp(grid, tt[w], ft[w]))
        Q.append(np.interp(grid, tt[w], pt[w]))
    F, Q = np.array(F), np.array(Q)
    for ax, A, col, lab in ((ax_ft, F, C_FT, "실측 FT"), (ax_pt, Q, C_PT, "PT")):
        med, q1, q3 = np.median(A, 0), np.percentile(A, 25, 0), np.percentile(A, 75, 0)
        ax.fill_between(grid, q1, q3, color=col, alpha=0.2, lw=0)
        ax.plot(grid, med, color=col, lw=2, marker="o", ms=3, label=f"{lab} 중앙값 (띠 25~75%)")
        ax.axvline(0, color=MUTED, lw=1, ls="--")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.tick_params(labelsize=8, colors=MUTED)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax_ft.set_title(f"{DAY} 하루, 켜진 구간 안에서 Hz 5550 → 4081 로 내려간 {len(F)}번을 0초에 맞춰 겹침", loc="left", fontsize=10)
    ax_ft.set_ylabel("유량", fontsize=9, color=MUTED)
    ax_pt.set_ylabel("PT (bar)", fontsize=9, color=MUTED)
    ax_pt.set_xlabel("Hz 가 내려간 순간부터 초 (틱 0.52초, 선형 보간)", fontsize=8.5, color=MUTED)
    return len(F)


def main():
    df = load()
    cyc = cycles(df)
    pick = {}
    for s, e in cyc:
        h = df.Hz.iloc[s:e].to_numpy()
        if e - s < 15 or len(np.unique(h)) < 2:
            continue
        m = round(mode(h))
        if m in (4081, 5550) and m not in pick:
            pick[m] = (s, e)
        if len(pick) == 2:
            break
    fig = plt.figure(figsize=(17, 15))
    gs = fig.add_gridspec(5, 2, height_ratios=[1, 1.4, 1.2, 1.3, 1.1], hspace=0.55, wspace=0.18)
    for col, m in enumerate((4081, 5550)):
        s, e = pick[m]
        axes = [fig.add_subplot(gs[r, col]) for r in range(3)]
        for a in axes[1:]:
            a.sharex(axes[0])
        ax_ft = draw_cycle(axes, df, s, e, f"사이클 예시 {col + 1} — {df.Time.iloc[s]:%H:%M:%S}, 대표 Hz {m}")
        if col == 0:
            ax_ft.legend(fontsize=8, frameon=False, loc="lower right")
    n = aligned(df, fig.add_subplot(gs[3, :]), fig.add_subplot(gs[4, :]))
    fig.suptitle(f"I7 다단 사이클 ({DAY}) — Hz 가 바뀌면 PT 는 바로 따라오고 실측 FT 는 1 ~ 2초 늦게 따라온다. "
                 "대표 Hz 로 돌아온 직후 틱이 FT 대표값에 들어가 FT 가 부푼다", x=0.01, ha="left", fontsize=11.5)
    fig.savefig(HERE / "15_I7_다단사이클.png", dpi=95, bbox_inches="tight")
    print("예시", {k: str(df.Time.iloc[v[0]]) for k, v in pick.items()}, "겹친 단계 변화", n)


if __name__ == "__main__":
    main()
