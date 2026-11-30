"""사건 12건(P01~P12) + 참고 1건 — 사건 직전에 모델 피처 8개와 모델 밖 신호가 어떻게 움직였나.

    python analyze_all.py

입력 (운영 PumpMonitor 재생, backend/leedytest/data/):
  replay_precursor/<짝>/<날>/cycles   P2·I2, P7·I7, P6·I6 (run_precursor_replay.py, 하루씩 재생)
  replay_hd4_0911/parts/P7_I7/cycles  P7·I7 09-11~12 (P07·P08 앞)
  replay_0914_1015/cycles             P1·I1 09-14~10-15 (P09~P12, 이어 돌린 재생)
  pump_check/precursor/circ_hourly.csv · dry_runs.csv · startups.csv (모델 밖 신호)

창 (T = 고장·조치 시각, tl = T 앞 마지막 자동 운전 사이클):
  h3   = [tl−3h, T)        직전 운전 3시간
  d1   = [tl−24h, tl−3h)   그 앞 하루
  base = [T−14d, tl−72h)   기준 (2주 ~ 사흘 전)
  after = T+30분 뒤 첫 자동 사이클 300개 (조치 뒤)
평소 폭 = 그 펌프 재생 전 기간 시간별 zn 중앙값의 |값| 95% 분위. 이것을 넘으면 '평소 밖'.

출력: incident_features.csv (사건·펌프·피처별), incident_extra.csv (사건·펌프별 모델 밖 신호)
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "backend" / "leedytest" / "data"
F8 = ["pump_resid", "r_phys", "t_self", "decel_half_sec", "release_half_sec", "ft_cv", "pt_std", "P0"]

#: id, 펌프, T, 메모
INCIDENTS = [
    ("P01", ["P2", "I2"], "2026-10-19 05:28", "P2 펌프 토출 불가 → 교체 (증상 05:28, 일지 06:00)"),
    ("P02", ["P7", "I7"], "2026-10-20 00:10", "HD4 POL IN·OUT 호스 누수 (정지 중 발견)"),
    ("P03", ["P7", "I7"], "2026-10-27 10:40", "HD4 믹싱헤드 유압유 누수"),
    ("P04", ["P7", "I7"], "2026-10-29 19:22", "HD4 인젝션 OUT 니플 교체"),
    ("P05", ["P6", "I6"], "2026-11-14 12:47", "HD3 POL IN 호스 터짐"),
    ("P06", ["P7", "I7"], "2026-11-13 08:15", "HD4 유압 OUT 호스"),
    ("P07", ["P7", "I7"], "2026-09-13 00:00", "HD4 몸통 유압 누유 (일요일 작업)"),
    ("P08", ["P7", "I7"], "2026-09-14 09:56:28", "P7 샤프트 파손"),
    ("P09", ["P1", "I1"], "2026-09-27 09:00", "HD1-1 믹싱헤드 교체 (연휴 뒤)"),
    ("P10", ["P1", "I1"], "2026-09-29 11:04", "HD1-1 원료 누수 → 니플 조임 (누수는 06:13 기동부터)"),
    ("P11", ["P1", "I1"], "2026-10-05 14:12", "HD1-1 POL IN 호스 터짐"),
    ("P12", ["P1", "I1"], "2026-10-11 00:00", "HD1-1 POL 오링·MDI 노즐 (정지 중 작업)"),
    ("참고", ["P7", "I7"], "2026-09-17 06:58", "P7 유량계 고장 (라벨 밖, 모델이 잡은 건)"),
]


def load_cycles():
    parts = []
    for prio, pattern, pumps, before in [
        (0, "replay_precursor/*/*/cycles/*.csv.gz", None, None),
        (1, "replay_hd4_0911/parts/P7_I7/cycles/*.csv.gz", None, "2026-09-14"),
        (2, "replay_0914_1015/cycles/*.csv.gz", {"P1", "I1"}, None),
    ]:
        for f in sorted(DATA.glob(pattern)):
            if before and f.name[:10] >= before:
                continue
            d = pd.read_csv(f, encoding="utf-8-sig", low_memory=False,
                            usecols=lambda c: c in {"pump", "t_start", "mode", "pump_level", "raw_K"} or c.startswith("zn_"))
            if pumps:
                d = d[d.pump.isin(pumps)]
            d["prio"] = prio
            parts.append(d)
    c = pd.concat(parts, ignore_index=True)
    c["t_start"] = pd.to_datetime(c.t_start, format="ISO8601")
    c = c[c["mode"] == "자동 운전"]
    c = c.sort_values(["pump", "t_start", "prio"]).drop_duplicates(["pump", "t_start"])
    c["alert"] = c.pump_level == "알림"
    return c.drop(columns=["prio", "mode", "pump_level"])


def main():
    c = load_cycles()
    print(c.groupby("pump").t_start.agg(["min", "max", "size"]))
    hourly = c.set_index("t_start").groupby("pump")[[f"zn_{f}" for f in F8]].resample("h").median()
    band = hourly.abs().groupby(level=0).quantile(0.95)

    circ = pd.read_csv(HERE / "circ_hourly.csv", parse_dates=["hour"])
    circ = circ[circ.circ_n >= 100]
    dry = pd.read_csv(HERE / "dry_runs.csv", parse_dates=["t0"])
    st = pd.read_csv(HERE / "startups.csv", parse_dates=["t_on"])
    st_p99 = st.groupby("pump").t_flow_s.quantile(0.99)

    rows, extra = [], []
    for iid, pumps, T, memo in INCIDENTS:
        T = pd.Timestamp(T)
        for p in pumps:
            a = c[(c.pump == p) & (c.t_start < T) & (c.t_start >= T - pd.Timedelta(days=14))]
            if a.empty:
                continue
            tl = a.t_start.max()
            w = {"h3": a[a.t_start >= tl - pd.Timedelta(hours=3)],
                 "d1": a[(a.t_start >= tl - pd.Timedelta(hours=24)) & (a.t_start < tl - pd.Timedelta(hours=3))],
                 "base": a[a.t_start < tl - pd.Timedelta(hours=72)],
                 # 조치 뒤 — T+30분 이후 첫 자동 사이클 300개. 앞에서 움직인 피처가 돌아왔나 (돌아와야 그 고장과 관련)
                 "after": c[(c.pump == p) & (c.t_start >= T + pd.Timedelta(minutes=30))].head(300)}
            h7 = hourly.loc[p]
            h7 = h7[(h7.index >= T - pd.Timedelta(days=7)) & (h7.index < T)].dropna(how="all")
            for f in F8:
                col = f"zn_{f}"
                r = {"incident": iid, "pump": p, "feature": f, "last_cycle": tl,
                     "band95": band.loc[p, col]}
                for k, d in w.items():
                    r[k] = d[col].median() if len(d) else np.nan
                    r[f"n_{k}"] = len(d)
                r["h3_minus_base"] = r["h3"] - r["base"]
                if len(h7) and h7[col].notna().any():
                    i = h7[col].abs().idxmax()
                    r["max7d"], r["max7d_at"] = h7.loc[i, col], i
                rows.append(r)
            # 모델 밖 신호
            e = {"incident": iid, "pump": p, "memo": memo, "last_cycle": tl,
                 "alert_h3": w["h3"].alert.mean(), "alert_d1": w["d1"].alert.mean(),
                 "alert_base": w["base"].alert.mean() if len(w["base"]) else np.nan}
            k = circ[(circ.pump == p) & (circ.hour + pd.Timedelta(hours=1) <= T) & (circ.hour >= T - pd.Timedelta(days=14))]
            if len(k):
                hl = k.hour.max()
                kb = k[k.hour < hl - pd.Timedelta(hours=72)].circ_K.median()
                e.update(circK_base=kb,
                         circK_d1=k[(k.hour >= hl - pd.Timedelta(hours=24)) & (k.hour < hl - pd.Timedelta(hours=3))].circ_K.median(),
                         circK_h3=k[k.hour >= hl - pd.Timedelta(hours=3)].circ_K.median())
                e["circK_h3_pct"] = (e["circK_h3"] / kb - 1) * 100 if kb else np.nan
                e["circK_d1_pct"] = (e["circK_d1"] / kb - 1) * 100 if kb else np.nan
                k7 = k[k.hour >= T - pd.Timedelta(days=7)]
                e["ratio_min_7d"] = k7.ratio_min.min()
            dr = dry[(dry.pump == p) & (dry.t0 < T) & (dry.t0 >= T - pd.Timedelta(days=7))]
            e["dry_runs_7d"] = len(dr)
            e["dry_first"] = dr.t0.min() if len(dr) else pd.NaT
            s7 = st[(st.pump == p) & (st.t_on < T) & (st.t_on >= T - pd.Timedelta(days=7))]
            e["starts_7d"] = len(s7)
            e["startup_max_s"] = s7.t_flow_s.max()
            e["startup_p99_all"] = st_p99.get(p)
            extra.append(e)

    f = pd.DataFrame(rows)
    f.to_csv(HERE / "incident_features.csv", index=False, float_format="%.3g")
    x = pd.DataFrame(extra)
    x.to_csv(HERE / "incident_extra.csv", index=False, float_format="%.3g")

    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 30)
    f["out"] = f.h3.abs() > f.band95
    show = f[(f.h3.abs() >= 0.5) | (f.h3_minus_base.abs() >= 0.5) | f.out | (f.max7d.abs() >= 1)]
    print(show[["incident", "pump", "feature", "base", "d1", "h3", "band95", "max7d", "max7d_at", "n_h3", "last_cycle"]]
          .round(2).to_string(index=False))
    print(x.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
