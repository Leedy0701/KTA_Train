"""I7 대표 Hz 4081 다단 사이클 — 원시 틱 값 그대로 + 운영 전처리가 실제로 낸 사이클 값.

    python model_review_1103/backend/leedytest/pressure/i7_raw_cases.py

원시: leedytest/data/pump_raw/YYYY-MM-DD.csv — 운영 펌프 모델 재생 입력 그대로 (틱 0.52초). 보간 · 가공 없음.
      Hz_Out_I7, g_s_SV_I7, Scale_Out___FT_I7, Scale_Out___PT_I7, Pump_BuildUp_I7, Shot_Injection_HD4_P1
모델 출력: leedytest/data/pressure/cycles.pkl — 운영 PumpProcessor.cycle_features 가 그 사이클에 실제로 낸 값
      (FT = 안정 구간 FT 중앙값, SV_class, PT, steady_src, n_clean_ticks · n_shot_ticks)
사례: 대표 Hz 4081 · 다단(n_hz_levels > 1) · 알람 없음 사이클 중 날짜별 하나씩 6개 (그날 정오에 가장 가까운 사이클).
출력: 16_I7_원시사례.png, i7_raw_cases_ticks.csv (사례 6개의 원시 틱 행), i7_raw_cases_model.csv (모델이 낸 사이클 값)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
LEEDY = HERE.parent
RAW = LEEDY / "data" / "pump_raw"
DAYS = ["2026-09-15", "2026-09-29", "2026-10-14", "2026-10-28", "2026-11-05", "2026-11-18"]
COLS = {"Hz_Out_I7": "Hz", "g_s_SV_I7": "SV", "Scale_Out___FT_I7": "FT", "Scale_Out___PT_I7": "PT",
        "Pump_BuildUp_I7": "BU", "Shot_Injection_HD4_P1": "shot"}
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def main():
    c = pd.read_pickle(LEEDY / "data" / "pressure" / "cycles.pkl")
    c = c[(c.pump == "I7") & (c.Hz.round() == 4081) & (c.n_hz_levels > 1) & ~c.flag_any.astype(bool)].copy()
    c["t"] = pd.to_datetime(c.t_start)
    picks = []
    for d in DAYS:
        x = c[c.t.dt.strftime("%Y-%m-%d") == d]
        if len(x):
            picks.append(x.iloc[(x.t - pd.Timestamp(d + " 12:00")).abs().argmin()])
    M = pd.DataFrame(picks)[["t_start", "t_end", "Hz", "SV_class", "FT", "FT_SV", "PT", "steady_src", "n_clean_ticks",
                             "n_shot_ticks", "n_ticks", "n_hz_levels"]]
    M.to_csv(HERE / "i7_raw_cases_model.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(4, len(picks), figsize=(4.3 * len(picks), 11), gridspec_kw={"height_ratios": [1, 1.5, 1.3, 0.35]})
    ticks_out = []
    for j, r in enumerate(picks):
        t0, t1 = pd.Timestamp(r.t_start), pd.Timestamp(r.t_end)
        raw = pd.read_csv(RAW / f"{t0:%Y-%m-%d}.csv", usecols=lambda k: k in ["Time", *COLS], encoding="utf-8-sig")
        raw["Time"] = pd.to_datetime(raw.Time, format="ISO8601")
        w = raw[(raw.Time >= t0 - pd.Timedelta(seconds=1.5)) & (raw.Time <= t1 + pd.Timedelta(seconds=1.5))].rename(columns=COLS)
        ticks_out.append(w.assign(case=j + 1))
        on = w.BU > 0
        ax_hz, ax_ft, ax_pt, ax_sh = axes[:, j]
        for ax in axes[:, j]:
            ax.fill_between(w.Time, 0, 1, where=~on, transform=ax.get_xaxis_transform(), color="#f3f2ee", lw=0, step="mid")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(labelsize=7.5, colors="#52514e")
        ax_hz.plot(w.Time, w.Hz, "o", ms=3.5, color="#6250d6")
        ax_ft.plot(w.Time, w.SV, "s", ms=3, color="#0b0b0b", mfc="white", label="SV 원시값")
        ax_ft.plot(w.Time, w.FT, "o", ms=3.5, color="#eb6834", label="FT 원시값")
        ax_ft.axhline(r.FT, color="#eb6834", lw=1, ls=":")
        ax_ft.axhline(r.SV_class, color="#0b0b0b", lw=1, ls=":")
        ax_pt.plot(w.Time, w.PT, "o", ms=3.5, color="#2a78d6")
        ax_sh.plot(w.Time, w.shot, "o", ms=2.5, color="#52514e")
        ax_sh.set_ylim(-0.3, 1.3)
        ax_sh.set_yticks([0, 1])
        ax_hz.set_title(f"사례 {j + 1}  {t0:%m-%d %H:%M:%S}\n모델 출력: FT {r.FT:.0f} · SV {r.SV_class:.0f} · FT/SV {r.FT_SV:.3f}\n"
                        f"PT {r.PT:.0f} · 출처 {r.steady_src} (clean {int(r.n_clean_ticks)} · shot {int(r.n_shot_ticks)} 틱)",
                        loc="left", fontsize=8.5)
        ax_sh.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        for a in (ax_hz, ax_ft, ax_pt):
            a.sharex(ax_sh)
            plt.setp(a.get_xticklabels(), visible=False)
        plt.setp(ax_sh.get_xticklabels(), rotation=30, ha="right")
        if j == 0:
            ax_hz.set_ylabel("Hz_Out_I7", fontsize=8.5)
            ax_ft.set_ylabel("FT · SV", fontsize=8.5)
            ax_pt.set_ylabel("PT (bar)", fontsize=8.5)
            ax_sh.set_ylabel("사출", fontsize=8.5)
            ax_ft.legend(fontsize=7.5, frameon=False, loc="lower right")
    pd.concat(ticks_out).to_csv(HERE / "i7_raw_cases_ticks.csv", index=False, encoding="utf-8-sig")
    fig.suptitle("I7 대표 Hz 4081 다단 사이클 6개 — 점 = 재생 입력 원시 틱 값 그대로(0.52초, 보간 없음), 회색 = BuildUp 꺼짐, "
                 "점선 = 운영 전처리가 그 사이클에 실제로 낸 FT 대표값(주황) · SV(검정)", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(HERE / "16_I7_원시사례.png", dpi=95)
    print(M.to_string(index=False))


if __name__ == "__main__":
    main()
