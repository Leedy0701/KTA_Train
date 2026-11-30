"""P07 ~ P12 (09-13 ~ 10-12 일지, 경고 로그 시작 10-15 전) 케이스가 같이 쓰는 데이터·지표.

hd4_common.py 를 펌프 아무거나로 일반화했다.
- 원시: cache/raw/pump/ 일별 CSV (09-11 ~). 순환 Hz·원료 탱크는 backend pump_settings.json 에서 읽는다.
- 모델 판정: 경고 로그(warnings.jsonl)가 10-15 부터라 이 기간은 재생으로만 본다 —
  backend/leedytest/data/replay_0914_1015/ (run_pump_replay.py, 운영 PumpMonitor 그대로, 09-14 07:00 ~ 10-15).
- 주의: 이 기간은 모델 학습·기준선 기간이다(기준선 09-10 ~ 10-03, AE 학습 ~09-27·보정 09-28 ~ 10-04).
  모델이 이 데이터를 "정상"으로 배운 상태라, 이 기간 판정은 실제 성능보다 둔하거나(학습에 섞임) 학습 제외 구간이면 그대로다.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review_lib import paths, pump_csv  # noqa: E402

SETTINGS = json.load(open(paths.BACKEND / "models" / "pump_cycle" / "pump_settings.json", encoding="utf-8"))
REPLAY_DIR = paths.BACKEND / "leedytest" / "data" / "replay_0914_1015"
SHORT = {"Scale_Out___": "", "Pump_BuildUp_": "BU_", "Hz_Out_": "Hz_", "g_s_SV_": "SV_", "TK_Temp_PV_": "TT_"}


def circ_hz(p):
    return int(SETTINGS["pumps"][p].get("circ_hz", SETTINGS["params"]["CIRC_HZ"]))


def tank(p):
    return SETTINGS["pumps"][p]["tank"]


def short(df):
    def f(c):
        for a, b in SHORT.items():
            c = c.replace(a, b)
        return c
    return df.rename(columns=f)


def raw(pumps, start, end, extra=()):
    """펌프 원시 (짧은 열 이름). PT 60000 넘는 값(0 밑을 부호 없는 16비트로 읽은 값)은 비운다. TT 는 ℃."""
    cols = pump_csv.pump_cols(pumps) + [f"Pump_Run_{p}" for p in pumps] + list(extra)
    df = short(pump_csv.load(start, end, cols))
    for p in pumps:
        df[f"PT_{p}"] = df[f"PT_{p}"].where(df[f"PT_{p}"] < 60000)
    for t in {tank(p) for p in pumps}:
        df[f"TT_{t}"] = df[f"TT_{t}"] / 10
    return df


def steady(df, p, buildup, hz=None, min_hold=20):
    """같은 Hz 지령이 min_hold 틱(약 10초) 넘게 이어진 틱. buildup=0 순환, 1 증압(자동 운전). K = PT/(FT/1000)²."""
    hold = df.groupby((df[f"Hz_{p}"] != df[f"Hz_{p}"].shift()).cumsum()).cumcount()
    m = (df[f"FT_{p}"] > 300) & df[f"PT_{p}"].notna() & (hold >= min_hold) & (df[f"BU_{p}"] == buildup)
    if hz is not None:
        m &= df[f"Hz_{p}"] == hz
    s = df.loc[m, [f"FT_{p}", f"PT_{p}", f"Hz_{p}", f"SV_{p}"]].copy()
    s.columns = ["FT", "PT", "Hz", "SV"]
    s["K"] = s.PT / (s.FT / 1000) ** 2
    s["FT_Hz"] = s.FT / s.Hz
    s["day"] = pd.to_datetime((s.index - pd.Timedelta(hours=6)).date)    # 06시 기준 가동일
    return s


def daily(df, p, auto_hz=None):
    """일별 고정 조건 — 순환(circ Hz) K·FT·PT, 자동 운전(가장 흔한 Hz 또는 auto_hz) K·FT/Hz."""
    c = steady(df, p, 0, circ_hz(p))
    a = steady(df, p, 1)
    hz = auto_hz or (a.Hz.value_counts().index[0] if len(a) else None)
    a = a[a.Hz == hz]
    out = c.groupby("day").agg(n_circ=("K", "size"), FT_circ=("FT", "median"), PT_circ=("PT", "median"),
                               K_circ=("K", "median"))
    out = out.join(a.groupby("day").agg(n_auto=("K", "size"), FT_auto=("FT", "median"), PT_auto=("PT", "median"),
                                        K_auto=("K", "median"), FT_Hz_auto=("FT_Hz", "mean")), how="outer")
    return out, hz


def hz_table(df, p, buildup=1, top=4, value="K"):
    """일별 × Hz 단계별 value 중앙값 (가장 흔한 Hz top 개). 레시피가 바뀌어도 같은 Hz 끼리 이어 본다."""
    s = steady(df, p, buildup)
    hz = s.Hz.value_counts().index[:top]
    t = s[s.Hz.isin(hz)].groupby(["day", "Hz"])[value].median().unstack()
    return t[sorted(hz)]


def before_after(df, p, t0, t1, hours=4, buildup=1, min_n=20):
    """작업 [t0, t1] 앞 hours 시간 vs 뒤 hours 시간 — 같은 Hz 단계끼리 K·PT·FT·FT/Hz 중앙값."""
    t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1)
    s = steady(df, p, buildup, circ_hz(p) if buildup == 0 else None)
    pre = s[(s.index >= t0 - pd.Timedelta(hours=hours)) & (s.index < t0)].assign(구간="전")
    post = s[(s.index > t1) & (s.index <= t1 + pd.Timedelta(hours=hours))].assign(구간="후")
    if pre.empty or post.empty:
        return pd.DataFrame()
    x = pd.concat([pre, post])
    t = x.groupby(["Hz", "구간"]).agg(n=("K", "size"), FT=("FT", "median"), PT=("PT", "median"),
                                    K=("K", "median"), FT_Hz=("FT_Hz", "mean")).unstack("구간")
    t = t[(t[("n", "전")] >= min_n) & (t[("n", "후")] >= min_n)]
    t[("K", "변화%")] = (t[("K", "후")] / t[("K", "전")] - 1) * 100
    t[("FT_Hz", "변화%")] = (t[("FT_Hz", "후")] / t[("FT_Hz", "전")] - 1) * 100
    return t


# --------------------------------------------------------------------------- #
# 재생 결과 (backend/leedytest/data/replay_0914_1015)
# --------------------------------------------------------------------------- #
def replay_cycles(pumps, start=None, end=None, src=None):
    """재생 사이클 판정 (자동 운전·zn_*·raw_*). t = 사이클 시작, day = 06시 기준 가동일.
    src: 재생 폴더 (기본 REPLAY_DIR, HD4 09-11 ~ 은 HD4_PRE_DIR)."""
    parts = []
    for f in sorted(((src or REPLAY_DIR) / "cycles").glob("*.csv.gz")):
        d = pd.Timestamp(f.name[:10])
        if (start and d < pd.Timestamp(start).normalize()) or (end and d >= pd.Timestamp(end)):
            continue
        c = pd.read_csv(f, encoding="utf-8-sig", low_memory=False)
        parts.append(c[c.pump.isin(pumps)])
    C = pd.concat(parts, ignore_index=True)
    C["t"] = pd.to_datetime(C.t_start)
    C["day"] = pd.to_datetime((C.t - pd.Timedelta(hours=6)).dt.date)
    return C


def daily_features(C, p):
    """자동 운전 사이클 일별 중앙값 — 모델 피처 원값·z, 알림 창 비율."""
    A = C[(C["mode"] == "자동 운전") & (C.pump == p)]
    return A.groupby("day").agg(
        n=("t", "size"), 알림창비율=("pump_level", lambda s: (s == "알림").mean()),
        FT_Hz=("raw_FT_Hz", "median"), PT=("raw_PT", "median"), K=("raw_K", "median"),
        pump_resid=("raw_pump_resid", "median"), r_phys=("raw_r_phys", "median"),
        z_resid=("zn_pump_resid", "median"), z_r=("zn_r_phys", "median"), z_P0=("zn_P0", "median"),
        z_tself=("zn_t_self", "median"), score=("score", "median"))


def replay_episodes(pumps=None, src=None):
    """재생 경고 한 건 = 한 행 (문제 피처 열 포함)."""
    ep = pd.read_csv((src or REPLAY_DIR) / "warning_episodes.csv", encoding="utf-8-sig",
                     parse_dates=["raised_kst", "cleared_kst"])
    return ep if pumps is None else ep[ep.pump.isin(pumps)]


# --------------------------------------------------------------------------- #
# 고장 전 경고 단계 — 화면에 나간 것 + 화면에 안 나간 "위험 신호"
# --------------------------------------------------------------------------- #
#: 운영 펌프 모델이 내는 단계 (backend pump_judge.WindowTracker · pump_realtime.pump_scores · Pump_Monitor)
#: ① 화면 경고   : Pump_Anomaly (over). 운영일 첫 '알림' 창에서 뜨고 근무 끝까지 유지 → 재생 warning_episodes 의 R####
#: ② 숨은 알림   : 펌프 창 등급 '알림'인데 화면 경고가 없음 (운영일 펌프당 1번·60분 대기 규칙에 막힘)
#: ③ 창 주의     : 최근 10사이클 점수 중앙값이 주의선을 넘음. Pump_Score.level = 주의 — 화면 표시 없음
#: ④ 사이클 주의 : 사이클 하나가 주의선(또는 알림선) 이상. Pump_Score.cycle_level — 화면 표시 없음
STAGES = ["① 화면 경고", "② 숨은 알림", "③ 창 주의", "④ 사이클 주의", "정상"]
HD4_PRE_DIR = paths.BACKEND / "leedytest" / "data" / "replay_hd4_0911"


def stage_cycles(C, ep):
    """자동 운전 사이클마다 그 순간의 가장 높은 단계 (`stage`)와 단계별 표시 열."""
    import numpy as np
    A = C[C["mode"] == "자동 운전"].copy()
    A["on_screen"] = False
    A["episode"] = None
    for r in ep.itertuples():
        end = r.cleared_kst if pd.notna(r.cleared_kst) else pd.Timestamp.max
        m = (A.pump == r.pump) & (A.t >= r.raised_kst) & (A.t <= end)
        A.loc[m, "on_screen"] = True
        A.loc[m, "episode"] = r.episode_id
    A["win_alert"] = A.pump_level == "알림"
    A["hidden_alert"] = A.win_alert & ~A.on_screen
    A["win_warn"] = A.pump_level == "주의"
    A["cyc_warn"] = A.level.isin(["주의", "알림"])
    A["stage"] = np.select([A.on_screen, A.win_alert, A.win_warn, A.cyc_warn], STAGES[:4], STAGES[4])
    return A


STAGE_COL = dict(zip(STAGES[:4], ["on_screen", "hidden_alert", "win_warn", "cyc_warn"]))


def lookback(A, ep, pumps, t_fail, days=7):
    """고장(조치) 전 days 일 — 펌프 × 단계: 사이클 수·비율, 처음·마지막 시각, 마지막부터 고장까지 시간.
    A: stage_cycles 결과. 같은 펌프의 전 기간 비율(평소)도 같이 낸다 — 평소에도 흔한 신호면 전조로 읽을 수 없다."""
    t_fail = pd.Timestamp(t_fail)
    t0 = t_fail - pd.Timedelta(days=days)
    rows = []
    for p in pumps:
        a = A[A.pump == p]
        w = a[(a.t >= t0) & (a.t < t_fail)]
        for s, col in STAGE_COL.items():
            hit = w[w[col]]
            rows.append({"pump": p, "단계": s, "사이클": len(hit), "비율_7일": len(hit) / max(len(w), 1),
                         "비율_평소": a[col].mean(),
                         "처음": hit.t.min() if len(hit) else pd.NaT, "마지막": hit.t.max() if len(hit) else pd.NaT,
                         "마지막→고장_h": (t_fail - hit.t.max()).total_seconds() / 3600 if len(hit) else None})
        rows.append({"pump": p, "단계": "자동 운전 사이클(전체)", "사이클": len(w), "비율_7일": None, "비율_평소": None,
                     "처음": w.t.min() if len(w) else pd.NaT, "마지막": w.t.max() if len(w) else pd.NaT,
                     "마지막→고장_h": (t_fail - w.t.max()).total_seconds() / 3600 if len(w) else None})
    out = pd.DataFrame(rows)
    out["비율_7일"] = out["비율_7일"].astype(float).round(3)
    out["비율_평소"] = out["비율_평소"].astype(float).round(3)
    out["마지막→고장_h"] = out["마지막→고장_h"].astype(float).round(1)
    return out


def screen_before(ep, pumps, t_fail, days=7):
    """고장(조치) 전 days 일 안에 떠 있던 화면 경고 (CM_검토_설계 2-2: 같은 설비키·조치 전 7일 = 사전 탐지 후보).
    lead_h = 경고가 뜬 시각 → 고장(조치). 조치때_떠있음 = 고장 시각에 아직 안 내려감."""
    t_fail = pd.Timestamp(t_fail)
    t0 = t_fail - pd.Timedelta(days=days)
    e = ep[ep.pump.isin(pumps) & (ep.raised_kst < t_fail)
           & (ep.cleared_kst.isna() | (ep.cleared_kst > t0))].copy()
    e["lead_h"] = ((t_fail - e.raised_kst).dt.total_seconds() / 3600).round(1)
    e["조치때_떠있음"] = e.cleared_kst.isna() | (e.cleared_kst > t_fail)
    return e[["episode_id", "pump", "raised_kst", "cleared_kst", "lead_h", "조치때_떠있음", "reason_first",
              "feature_first_ko", "features_first_over05", "peak_feature"]]


def ladder(A, p, onset, end):
    """이상이 시작된 시각(onset)부터 end 까지 — 단계마다 처음 나온 시각과 onset 뒤 걸린 분.
    첫 자동 운전 사이클도 같이 낸다 (정지 중 시작된 고장은 첫 사이클이 곧 첫 판정 기회다)."""
    onset, end = pd.Timestamp(onset), pd.Timestamp(end)
    a = A[(A.pump == p) & (A.t >= onset) & (A.t < end)]
    rows = [{"단계": "첫 자동 운전 사이클", "시각": a.t.min() if len(a) else pd.NaT}]
    # 낮은 단계부터. 창 '알림'은 화면에 떴든 안 떴든 창이 알림에 닿은 시각으로 본다
    for s, col in [(STAGES[3], "cyc_warn"), (STAGES[2], "win_warn"), ("창 알림 (②·① 공통)", "win_alert"),
                   (STAGES[0], "on_screen")]:
        hit = a[a[col]]
        rows.append({"단계": s, "시각": hit.t.min() if len(hit) else pd.NaT})
    out = pd.DataFrame(rows)
    out["onset 뒤 분"] = ((out["시각"] - onset).dt.total_seconds() / 60).round(1)
    out.insert(0, "pump", p)
    return out


def stage_daily(A, p, start=None, end=None):
    """펌프 하루(06시 기준)별 — 단계 비율과 대표 피처 편차 중앙값."""
    a = A[A.pump == p]
    if start is not None:
        a = a[a.t >= pd.Timestamp(start)]
    if end is not None:
        a = a[a.t < pd.Timestamp(end)]
    return a.groupby("day").agg(
        n=("t", "size"), 화면경고=("on_screen", "mean"), 숨은알림=("hidden_alert", "mean"), 창주의=("win_warn", "mean"), 사이클주의=("cyc_warn", "mean"), score=("score", "median"),
        z_r=("zn_r_phys", "median"), z_P0=("zn_P0", "median"), z_resid=("zn_pump_resid", "median"),
        z_tself=("zn_t_self", "median"), z_ftcv=("zn_ft_cv", "median")).round(3)


def stage_hourly(A, p, start, end, freq="1h"):
    """펌프 시간대별 — 단계 비율·피처 편차 (고장 직전 확대용)."""
    a = A[(A.pump == p) & (A.t >= pd.Timestamp(start)) & (A.t < pd.Timestamp(end))]
    return a.groupby(a.t.dt.floor(freq)).agg(
        n=("t", "size"), 화면경고=("on_screen", "mean"), 숨은알림=("hidden_alert", "mean"), 창주의=("win_warn", "mean"),
        사이클주의=("cyc_warn", "mean"), score=("score", "median"), z_r=("zn_r_phys", "median"),
        z_P0=("zn_P0", "median"), z_resid=("zn_pump_resid", "median")).round(3)


STAGE_COLOR = {STAGES[0]: "tab:red", STAGES[1]: "tab:purple", STAGES[2]: "tab:orange", STAGES[3]: "gold",
               STAGES[4]: "lightgray"}


def stage_plot(A, ep, pumps, start, end, marks=None, z="zn_r_phys", title=""):
    """펌프마다 두 줄: (위) 사이클 단계 점 + 화면 경고 막대, (아래) 피처 편차 z. marks: {이름: 시각 또는 (시작, 끝)}."""
    import matplotlib.pyplot as plt
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    fig, axes = plt.subplots(2 * len(pumps), 1, figsize=(16, 2.4 * len(pumps) + 1.2), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.6] * len(pumps)})
    for i, p in enumerate(pumps):
        ax, az = axes[2 * i], axes[2 * i + 1]
        a = A[(A.pump == p) & (A.t >= start) & (A.t < end)]
        for k, s in enumerate(reversed(STAGES)):
            x = a[a.stage == s]
            ax.scatter(x.t, [k] * len(x), s=4, color=STAGE_COLOR[s], label=s)
        for r in ep[(ep.pump == p)].itertuples():
            e0 = max(r.raised_kst, start)
            e1 = min(r.cleared_kst if pd.notna(r.cleared_kst) else end, end)
            if e1 > e0:
                ax.axvspan(e0, e1, color="tab:red", alpha=0.12)
                ax.text(e0, len(STAGES) - 0.4, r.episode_id, fontsize=7, color="tab:red", va="top")
        ax.set_yticks(range(len(STAGES)), list(reversed(STAGES)), fontsize=7)
        ax.set_ylim(-0.6, len(STAGES) - 0.2)
        ax.set_ylabel(p, rotation=0, labelpad=18, fontsize=11)
        az.scatter(a.t, a[z].clip(-6, 6), s=3, color="tab:blue")
        az.axhline(1, color="tab:red", lw=0.6, ls=":"); az.axhline(-1, color="tab:red", lw=0.6, ls=":")
        az.axhline(0, color="k", lw=0.4)
        az.set_ylabel(f"{p} {z.replace('zn_', '')}\n(±1 정상 한계)", fontsize=8)
    for ax in axes:
        for name, v in (marks or {}).items():
            if isinstance(v, tuple):
                ax.axvspan(pd.Timestamp(v[0]), pd.Timestamp(v[1]), color="k", alpha=0.15)
            else:
                ax.axvline(pd.Timestamp(v), color="k", ls="--", lw=1)
    for name, v in (marks or {}).items():
        x = pd.Timestamp(v[0] if isinstance(v, tuple) else v)
        axes[0].text(x, len(STAGES) - 0.3, name, fontsize=8, ha="left", va="bottom")
    axes[0].legend(loc="lower right", ncol=5, fontsize=7, markerscale=3, bbox_to_anchor=(1, 1.12))
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    axes[-1].set_xlim(start, end)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig
