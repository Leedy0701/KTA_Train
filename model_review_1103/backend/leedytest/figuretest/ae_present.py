"""펌프 한 대의 AE 잔차 조사 — ae_replay.py 결과를 운영 AE 로 다시 풀어 그림·표를 만든다.

    python model_review_1103/backend/leedytest/figuretest/ae_present.py --pump P1

잔차 = AE 입력 x - AE 복원 x^ (표준화 단위: (값 - 묶음 기준 중앙값) / scale, pump_judge.prepare 와 같음).
사이클 AE 점수 = 관측된 피처의 잔차² 평균 (pump_judge.score_from_errors). 운영 점수와 같은지 확인한다.
출력: figuretest/present/<펌프 소문자>/ (그림 PNG, 표 CSV, 요약 md)
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LEEDY = HERE.parent
sys.path.insert(0, str(LEEDY.parents[1]))                      # model_review_1103
from review_lib import backend  # noqa: E402

backend.use("v2.1")
with contextlib.redirect_stdout(io.StringIO()):
    import torch  # noqa: E402
    from tools_yeji.pump_models.pump_judge import FEATURES, CycleScorer, add_group, prepare  # noqa: E402

import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

PUMP, SRC, OUT = None, None, None          # main 에서 --pump 로 정한다
KO = {"pump_resid": "펌프 잔차", "r_phys": "압력/기대", "t_self": "응답 시간", "decel_half_sec": "감속 반감",
      "release_half_sec": "압력 해제 반감", "ft_cv": "유량 흔들림", "pt_std": "압력 흔들림", "P0": "시작 전 압력"}
COL = dict(zip(FEATURES, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]))
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#ecebe7"
PERIODS = [("학습", "2026-09-10", "2026-09-28"), ("보정", "2026-09-28", "2026-10-05"), ("테스트", "2026-10-05", "2026-11-21")]
#: 펌프별 표시할 사건 (labels_incidents.csv). 같은 헤드 슬롯 POL·ISO 짝에 같은 사건을 표시한다. OUT·HOLD 포함
_HD1_1 = [("P09 헤드 교체", "2026-09-27 09:00"), ("P10 I1 누수", "2026-09-29 11:00"), ("P11 P1 호스", "2026-10-05 14:10"),
          ("P12 오링·노즐", "2026-10-11 00:00")]
_HD1_2 = [("P01 P2 펌프 고장", "2026-10-19 05:28")]
_HD3 = [("P05 3번 헤드 호스", "2026-11-14 12:45")]          # 일지 3-1(공무반)·3-2(기계실), 데이터로는 P6 (cases/P05.md)
_HD4 = [("P08 P7 샤프트 파손", "2026-09-14 09:56"), ("참고 P7 유량계", "2026-09-17 06:58"), ("P02 P7 호스", "2026-10-20 00:10"),
        ("P03 HD4 유압", "2026-10-27 10:40"), ("P04 HD4 니플", "2026-10-29 19:40"), ("P06 HD4 유압 호스", "2026-11-13 08:20")]
EVENTS_BY_PUMP = {"P1": _HD1_1, "I1": _HD1_1, "P2": _HD1_2, "I2": _HD1_2, "P5": _HD3, "I5": _HD3, "P6": _HD3, "I6": _HD3,
                  "P7": _HD4, "I7": _HD4}                    # HD2 (P3·I3·P4·I4) 는 사건 없음
EVENTS = []


def period(t):
    for name, a, b in PERIODS:
        if pd.Timestamp(a) <= t < pd.Timestamp(b):
            return name
    return "?"


def load():
    with contextlib.redirect_stdout(io.StringIO()):
        sc = CycleScorer.load()
    df = pd.read_pickle(SRC)
    df = df[df["mode"] == "자동 운전"].copy()
    df["pump"] = PUMP
    df["material"] = "POL"
    df = add_group(df).reset_index(drop=True)
    X, M, C = prepare(df, sc.stats)
    sc.model.eval()
    with torch.no_grad():
        R = sc.model(torch.from_numpy(X), torch.from_numpy(C)).numpy()
    res = np.where(M > 0, X - R, np.nan)
    df["score"] = np.nanmean(res ** 2, axis=1)
    for j, f in enumerate(FEATURES):
        df[f"x_{f}"] = np.where(M[:, j] > 0, X[:, j], np.nan)
        df[f"rec_{f}"] = np.where(M[:, j] > 0, R[:, j], np.nan)
        df[f"res_{f}"] = res[:, j]
        df[f"err_{f}"] = res[:, j] ** 2
        zq = df.group.map({g: sc.stats[g]["zq"][f] for g in sc.stats if g.startswith(PUMP + "|")})
        df[f"zn_{f}"] = df[f"x_{f}"] / zq
    thr = {g: sc.thr[g] for g in sc.thr if g.startswith(PUMP + "|")}
    df["thr_cycle_alert"] = df.group.map({g: v["alert"]["cycle"] for g, v in thr.items()})
    df["thr_roll_alert"] = df.group.map({g: v["alert"]["roll"] for g, v in thr.items()})
    df["score_ratio"] = df.score / df.thr_roll_alert
    df["t"] = pd.to_datetime(df.t_start)
    df["day"] = (df.t - pd.Timedelta(hours=6)).dt.normalize()
    df["hour"] = df.t.dt.floor("h")
    df["period"] = df.t.apply(period)
    return df, sc, thr


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)


def marks(ax, text=False):
    for name, a, b in PERIODS[:2]:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="#f3f2ee" if name == "학습" else "#e9f0fa", lw=0, zorder=0)
    for name, t in EVENTS:
        ax.axvline(pd.Timestamp(t), color=MUTED, lw=0.8, ls="--", zorder=1)
        if text:
            ax.text(pd.Timestamp(t), 1.0, " " + name, transform=ax.get_xaxis_transform(), fontsize=7, color=MUTED,
                    va="top", rotation=90)


def fig_score(df):
    h = df.groupby("hour").agg(r=("score_ratio", "median"), alert=("pump_level", lambda s: (s == "알림").mean()))
    d = df.groupby("day").agg(r=("score_ratio", "median"), alert=("pump_level", lambda s: (s == "알림").mean()))
    fig, axes = plt.subplots(2, 1, figsize=(15, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax = axes[0]
    marks(ax, text=True)
    ax.scatter(h.index, h.r, s=4, color="#b9d3f2", lw=0, zorder=2)
    ax.plot(d.index + pd.Timedelta(hours=15), d.r, color="#2a78d6", lw=2, zorder=3)
    ax.axhline(1, color="#e34948", lw=1)
    ax.text(df.t.max(), 1.02, "창 알림선 (묶음별 문턱 = 1)", color=INK, fontsize=8, ha="right", va="bottom")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("AE 점수 ÷ 창 알림선\n(점: 시간 중앙값, 선: 일)", fontsize=9, color=MUTED)
    style(ax)
    ax = axes[1]
    marks(ax)
    ax.bar(d.index + pd.Timedelta(hours=6), d.alert * 100, width=0.8, color="#eb6834", zorder=2)
    ax.set_ylabel("펌프 창 '알림'\n사이클 비율 (%)", fontsize=9, color=MUTED)
    style(ax)
    fig.suptitle(f"{PUMP} AE 점수 — 회색 띠 학습(~09-27), 파란 띠 보정(09-28~10-04), 이후 테스트", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "01_AE점수_시간.png", dpi=100)
    plt.close(fig)


def fig_residual_time(df):
    fig, axes = plt.subplots(len(FEATURES), 1, figsize=(15, 2.0 * len(FEATURES)), sharex=True)
    for ax, f in zip(axes, FEATURES):
        marks(ax)
        h = df.groupby("hour").agg(x=(f"x_{f}", "median"), res=(f"res_{f}", "median"))
        d = df.groupby("day").agg(x=(f"x_{f}", "median"), res=(f"res_{f}", "median"))
        ax.plot(d.index + pd.Timedelta(hours=15), d.x, color="#a3a29d", lw=1.4, label="입력 x (일 중앙값)", zorder=2)
        ax.scatter(h.index, h.res, s=3, color=COL[f], alpha=0.35, lw=0, zorder=2)
        ax.plot(d.index + pd.Timedelta(hours=15), d.res, color=COL[f], lw=2, label="잔차 x - x^ (일 중앙값)", zorder=3)
        ax.axhline(0, color=MUTED, lw=0.6)
        lim = np.nanpercentile(np.abs(np.r_[h.res.dropna(), h.x.dropna()]), 99.5) * 1.1 + 0.2
        ax.set_ylim(-lim, lim)
        ax.set_ylabel(f"{KO[f]}\n{f}", fontsize=8, color=INK)
        style(ax)
    axes[0].legend(loc="upper right", fontsize=8, frameon=False, ncol=2)
    fig.suptitle(f"{PUMP} 피처별 AE 잔차 (표준화 단위) — 회색 선 = AE 입력(기준 대비 편차), 색 = 입력 - 복원. 점: 시간 중앙값",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(OUT / "02_피처별_잔차_시간.png", dpi=100)
    plt.close(fig)


def fig_share(df):
    e = df.groupby("day")[[f"err_{f}" for f in FEATURES]].mean()
    e.columns = FEATURES
    share = e.div(e.sum(axis=1), axis=0) * 100
    tot = df.groupby("day").score.mean()
    fig, axes = plt.subplots(2, 1, figsize=(15, 6.5), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    ax = axes[0]
    marks(ax)
    ax.bar(tot.index + pd.Timedelta(hours=6), tot, width=0.8, color="#a3a29d", zorder=2)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("하루 평균\nAE 점수", fontsize=9, color=MUTED)
    style(ax)
    ax = axes[1]
    bottom = np.zeros(len(share))
    x = share.index + pd.Timedelta(hours=6)
    for f in FEATURES:
        ax.bar(x, share[f], bottom=bottom, width=0.8, color=COL[f], edgecolor="white", lw=0.6, label=KO[f], zorder=2)
        bottom += share[f].to_numpy()
    ax.set_ylim(0, 100)
    ax.set_ylabel("점수(잔차²) 중\n피처별 몫 (%)", fontsize=9, color=MUTED)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False)
    style(ax)
    fig.suptitle(f"{PUMP} AE 점수를 어느 피처가 만들었나 — 하루 평균 잔차²의 피처별 몫", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "03_점수_피처별_몫.png", dpi=100)
    plt.close(fig)
    return share


def fig_recon(df):
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.4))
    rows = []
    for ax, f in zip(axes.flat, FEATURES):
        x, r = df[f"x_{f}"], df[f"rec_{f}"]
        ok = x.notna() & r.notna()
        x, r = x[ok], r[ok]
        lim = np.nanpercentile(np.abs(x), 99.5) * 1.1 + 0.3
        ax.hexbin(x.clip(-lim, lim), r.clip(-lim, lim), gridsize=45, bins="log", cmap="Blues", mincnt=1,
                  extent=(-lim, lim, -lim, lim))
        ax.plot([-lim, lim], [-lim, lim], color="#e34948", lw=0.8)
        tr = df.loc[ok & (df.period == "학습")]
        slope = np.polyfit(tr[f"x_{f}"], tr[f"rec_{f}"], 1)[0] if len(tr) > 10 else np.nan
        slope_all = np.polyfit(x, r, 1)[0]
        ax.set_title(f"{KO[f]}  기울기 학습 {slope:.2f} · 전체 {slope_all:.2f}", fontsize=9, color=INK)
        ax.set_xlabel("입력 x", fontsize=8, color=MUTED)
        ax.set_ylabel("복원 x^", fontsize=8, color=MUTED)
        style(ax)
        rows.append({"feature": f, "slope_train": round(slope, 3), "slope_all": round(slope_all, 3)})
    fig.suptitle(f"{PUMP} 입력 대 복원 — 빨간 선(x^ = x)에 붙으면 AE 가 그 변화를 '정상으로 따라 만든다' (잔차 작음), "
                 "가로로 누우면 '설명 못 함' (잔차 = 입력)", x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "04_입력_대_복원.png", dpi=100)
    plt.close(fig)
    return pd.DataFrame(rows)


def fig_period(df):
    per = ["학습", "보정", "테스트"]
    fig, ax = plt.subplots(figsize=(15, 4.8))
    w = 0.26
    for k, p in enumerate(per):
        d = df[df.period == p]
        data = [d[f"res_{f}"].dropna().to_numpy() for f in FEATURES]
        pos = np.arange(len(FEATURES)) + (k - 1) * w
        bp = ax.boxplot(data, positions=pos, widths=w * 0.85, whis=(1, 99), showfliers=False, patch_artist=True)
        for b in bp["boxes"]:
            b.set(facecolor=["#c3c2b7", "#b9d3f2", "#2a78d6"][k], edgecolor="white")
        for m in bp["medians"]:
            m.set(color=INK)
        ax.plot([], [], color=["#c3c2b7", "#b9d3f2", "#2a78d6"][k], lw=8, label=f"{p} ({len(d):,} 사이클)")
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xticks(range(len(FEATURES)), [f"{KO[f]}\n{f}" for f in FEATURES], fontsize=8)
    ax.set_ylabel("잔차 x - x^ (표준화 단위)\n상자 25~75%, 수염 1~99%", fontsize=9, color=MUTED)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    style(ax)
    fig.suptitle(f"{PUMP} 피처별 잔차 분포 — 학습·보정·테스트 구간", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "05_구간별_잔차_분포.png", dpi=100)
    plt.close(fig)


def fig_hourofday(df):
    d = df[df.period == "테스트"].copy()
    d["hod"] = d.t.dt.hour
    g = d.groupby("hod")
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
    ax = axes[0]
    for f in FEATURES:
        ax.plot(g[f"res_{f}"].median().index, g[f"res_{f}"].median().values, color=COL[f], lw=1.8, marker="o", ms=3,
                label=KO[f])
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("시 (테스트 구간)", fontsize=8, color=MUTED)
    ax.set_ylabel("잔차 중앙값", fontsize=9, color=MUTED)
    ax.legend(fontsize=7.5, frameon=False, ncol=2)
    style(ax)
    ax = axes[1]
    ax.bar(g.score_ratio.median().index, g.score_ratio.median().values, color="#2a78d6", width=0.75)
    ax.axhline(1, color="#e34948", lw=1)
    ax.set_xlabel("시 (테스트 구간)", fontsize=8, color=MUTED)
    ax.set_ylabel("AE 점수 ÷ 창 알림선 (중앙값)", fontsize=9, color=MUTED)
    style(ax)
    fig.suptitle(f"{PUMP} 하루 중 시간대별 잔차·점수 (테스트 구간 10-05~)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "06_시간대별.png", dpi=100)
    plt.close(fig)


def fig_events(df):
    fig, axes = plt.subplots(len(EVENTS), 1, figsize=(15, 3.0 * len(EVENTS)), squeeze=False)
    axes = axes[:, 0]
    for ax, (name, t) in zip(axes, EVENTS):
        t = pd.Timestamp(t)
        a, b = t - pd.Timedelta(days=3), t + pd.Timedelta(days=3)
        d = df[(df.t >= a) & (df.t < b)]
        h = d.groupby("hour")[[f"res_{f}" for f in FEATURES]].median()
        for f in FEATURES:
            ax.plot(h.index, h[f"res_{f}"], color=COL[f], lw=1.4, marker="o", ms=2, label=KO[f])
        ax.axvline(t, color=INK, lw=1, ls="--")
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xlim(a, b)
        ax.set_title(f"{name} ({t:%m-%d %H:%M}) 앞뒤 3일 — 시간 중앙값 잔차", loc="left", fontsize=9.5, color=INK)
        style(ax)
    axes[0].legend(fontsize=7.5, frameon=False, ncol=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "07_사건_앞뒤.png", dpi=100)
    plt.close(fig)


def main(pump):
    global PUMP, SRC, OUT, EVENTS
    PUMP, SRC, OUT = pump, LEEDY / "data" / f"{pump.lower()}_ae" / "cycles.pkl", HERE / "present" / pump.lower()
    EVENTS = EVENTS_BY_PUMP.get(pump, [])
    OUT.mkdir(parents=True, exist_ok=True)
    df, sc, thr = load()
    raw = pd.read_pickle(SRC)
    chk = df[["score", "score_rt"]].dropna()
    match = float(np.abs(chk.score - chk.score_rt).max())
    fig_score(df)
    fig_residual_time(df)
    share = fig_share(df)
    slopes = fig_recon(df)
    fig_period(df)
    fig_hourofday(df)
    if EVENTS:
        fig_events(df)
    # 표
    day = df.groupby("day").agg(n=("t", "size"), score_med=("score", "median"), ratio_med=("score_ratio", "median"),
                                alert_frac=("pump_level", lambda s: (s == "알림").mean()),
                                **{f"res_{f}": (f"res_{f}", "median") for f in FEATURES},
                                **{f"x_{f}": (f"x_{f}", "median") for f in FEATURES})
    day.round(4).to_csv(OUT / f"{PUMP.lower()}_일별_잔차.csv", encoding="utf-8-sig")
    per = []
    for p in ["학습", "보정", "테스트"]:
        d = df[df.period == p]
        r = {"구간": p, "사이클": len(d), "점수 중앙값": round(d.score.median(), 3),
             "창 알림 비율%": round((d.pump_level == "알림").mean() * 100, 1)}
        e = d[[f"err_{f}" for f in FEATURES]].mean()
        for f in FEATURES:
            r[f"{f} |잔차| 중앙"] = round(d[f"res_{f}"].abs().median(), 3)
            r[f"{f} 몫%"] = round(e[f"err_{f}"] / e.sum() * 100, 1)
        per.append(r)
    per = pd.DataFrame(per)
    per.to_csv(OUT / f"{PUMP.lower()}_구간별_요약.csv", index=False, encoding="utf-8-sig")
    slopes.to_csv(OUT / f"{PUMP.lower()}_입력대복원_기울기.csv", index=False, encoding="utf-8-sig")
    grp = df.groupby("group").agg(n=("t", "size"), score_med=("score", "median"),
                                  alert=("pump_level", lambda s: (s == "알림").mean())).round(3)
    grp.to_csv(OUT / f"{PUMP.lower()}_묶음별.csv", encoding="utf-8-sig")
    meta = {"사이클 전체": len(raw), "자동 운전": len(df), "기간": f"{df.t.min():%Y-%m-%d} ~ {df.t.max():%Y-%m-%d}",
            "운영 점수와 최대 차이": match, "모드": raw["mode"].value_counts().to_dict()}
    json.dump(meta, open(OUT / f"{PUMP.lower()}_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(meta, ensure_ascii=False, default=str))
    print(per.T.to_string())
    print(slopes.to_string(index=False))
    print(grp.to_string())
    if not (OUT / "README.md").exists():                          # 사람이 쓴 README(P1·P2·P7)는 덮어쓰지 않는다
        write_readme(df, day, per, slopes, grp, meta)


def _md(t):
    """DataFrame → 마크다운 표."""
    cols = list(t.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    return "\n".join(lines)


def write_readme(df, day, per, slopes, grp, meta):
    """자동 요약 README — 숫자만 (관찰 문장은 그림을 보고 덧붙인다)."""
    p = PUMP.lower()
    t1 = per[["구간", "사이클", "점수 중앙값", "창 알림 비율%"]].copy()
    t1["점수 중앙값"] = t1["점수 중앙값"].astype(float).round(3)
    t1["점수 몫이 큰 피처 (%)"] = [" · ".join(f"{KO[f]} {r[f'{f} 몫%']:.0f}" for f in
                                         sorted(FEATURES, key=lambda f: -r[f"{f} 몫%"])[:3]) for _, r in per.iterrows()]
    slopes = slopes.astype({"slope_train": float, "slope_all": float}).round(3)
    t2 = slopes.assign(피처=slopes.feature.map(KO))[["피처", "feature", "slope_train", "slope_all"]]
    t2.columns = ["피처", "이름", "기울기 (학습)", "기울기 (전체)"]
    grp = grp.astype({"score_med": float, "alert": float}).round(3)
    t3 = grp.reset_index().rename(columns={"group": "묶음", "n": "사이클", "score_med": "점수 중앙값", "alert": "창 알림 비율"})
    big = []
    ok = day[day.n >= 30]
    for f in FEATURES:
        r = ok[f"res_{f}"].abs().idxmax()
        big.append({"피처": KO[f], "날 (06시 기준)": f"{r:%m-%d}", "사이클": int(ok.loc[r, "n"]),
                    "입력 x": round(float(ok.loc[r, f"x_{f}"]), 2), "잔차": round(float(ok.loc[r, f"res_{f}"]), 2)})
    t4 = pd.DataFrame(big)
    top = day[day.n >= 30].sort_values("alert_frac", ascending=False).head(5)
    t5 = pd.DataFrame({"날": [f"{d:%m-%d}" for d in top.index], "사이클": top.n.astype(int),
                       "창 알림 비율%": (top.alert_frac * 100).round(1), "점수 중앙값": top.score_med.astype(float).round(3)})
    small = day[day.n < 30]
    ev = " · ".join(f"{n} ({t[5:16]})" for n, t in EVENTS) or "없음 (같은 헤드 슬롯 사건 없음)"
    text = f"""# {PUMP} AE 잔차

> 만든 날 {pd.Timestamp.now():%Y-%m-%d} · 데이터 {meta['기간']} · {PUMP} 자동 운전 사이클 {meta['자동 운전']:,}개 (전체 {meta['사이클 전체']:,})
> 재현: `figuretest/ae_replay.py --pump {PUMP}` → `figuretest/ae_present.py --pump {PUMP}`
> 정의·그림 목록은 [`../p1/README.md`](../p1/README.md)와 같다. 다시 계산한 AE 점수와 운영 점수의 최대 차이는 {meta['운영 점수와 최대 차이']:.4f}이다.
> 표시한 사건: {ev}
> 이 README 는 숫자만 자동으로 뽑은 것이다. 관찰은 그림(02 피처별 잔차, 07 사건 앞뒤)을 보고 덧붙인다.

## 구간별

{_md(t1)}

## 입력 대 복원 기울기 (`04_입력_대_복원.png`)

1이면 AE 가 입력을 그대로 복원한다(잔차 작음). 작을수록 그 피처의 변화가 잔차로 남는다.

{_md(t2)}

## 묶음별

{_md(t3)}

## 잔차가 가장 컸던 날 (피처별, 자동 운전 30사이클 이상인 날, 일 중앙값)

{_md(t4)}

## 창 알림 비율이 높았던 날 (30사이클 이상)

{_md(t5)}

자동 운전이 30사이클 미만인 날 {len(small)}일: {", ".join(f"{d:%m-%d}({int(n)})" for d, n in small.n.items()) or "없음"} — 그날 일 중앙값은 표본이 적다.
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pump", required=True, help="예: P1")
    main(ap.parse_args().pump)
