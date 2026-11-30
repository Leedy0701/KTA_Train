"""진경고 중 실제 사건으로 이어진 것 / 아닌 것 세기.

이어진 진경고: 어떤 사건의 (고장 시각 - --before-h) 에 그 사건 관련 디바이스
(device_key 의 PUMP + HEAD 소속 펌프) 에서 켜져 있던 진경고. 나머지는 '사건 없음'.
규칙 조합은 sweep_split / sweep_window 와 같은 방식(가동 구간 정의 포함)으로 다시 계산한다.

사용: python true_warning_vs_incident.py -o incident_check/true_vs_incident.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from incident_true_check import LABELS, PUMP_SETTINGS, device_pumps
from operating_days import parse_split, period_start
from sweep_split import WARN_DIR, cycle_starts, operating_sets
from true_warning import load_detections, make_calendar, run_state_machine

CONFIGS = [  # 이름, 분할, 발생 횟수, 창(None = 연속)
    ("1구간 · 3일 연속", "0", 3, None),
    ("2구간 03·15 · 6구간 연속", "3,15", 6, None),
    ("2구간 06:30·15:30 · 5구간 연속 (연속 규칙 최적)", "6:30,15:30", 5, None),
    ("3구간 · 9구간 연속", "6:30,12:30,18:30", 9, None),
    ("3구간 · 2일(6구간) 중 5구간 이상", "6:30,12:30,18:30", 5, 6),
    ("3구간 · 3일(9구간) 중 6구간 이상 (창 규칙 최적)", "6:30,12:30,18:30", 6, 9),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", choices=["reason", "pump"], default="reason")
    ap.add_argument("--ids", default="P01,P02,P03,P04,P05,P06")
    ap.add_argument("--grace", type=int, default=2)
    ap.add_argument("--before-h", type=float, default=24)
    ap.add_argument("--start", default="2026-10-15")
    ap.add_argument("--end", default="2026-11-15")
    ap.add_argument("-o", "--out", default="incident_check/true_vs_incident.csv")
    a = ap.parse_args()

    with open(PUMP_SETTINGS, encoding="utf-8") as f:
        heads = {k: v["head"] for k, v in json.load(f)["pumps"].items()}
    lab = pd.read_csv(LABELS, encoding="utf-8-sig").set_index("incident_id")
    incidents = {i: (pd.Timestamp(lab.loc[i, "start_dt"]) - pd.Timedelta(hours=a.before_h),
                     set(device_pumps(lab.loc[i, "device_key"], heads))) for i in a.ids.split(",")}
    cyc = cycle_starts()
    det_raw = load_detections([WARN_DIR], [0])
    start, end = pd.Timestamp(a.start), pd.Timestamp(a.end)

    rows = []
    for name, s, n, w in CONFIGS:
        split = parse_split(s)
        op = operating_sets(cyc, split, 500, 10)
        det = det_raw.copy()
        det["period"] = period_start(det["ts_kst"], split)
        calendar, after_end = make_calendar(start, end, split)
        det = det[det["period"].isin(set(calendar))]
        _, _, eps = run_state_machine(det, a.unit, n, a.grace, calendar, after_end, op, w)
        for e in eps.itertuples():
            linked = [i for i, (cut, pumps) in incidents.items()
                      if e.pump in pumps and e.raised_kst <= cut and (pd.isna(e.cleared_kst) or e.cleared_kst > cut)]
            rows.append({"config": name, "pump": e.pump, "reason": getattr(e, "reason", e.reasons),
                         "raised_kst": e.raised_kst, "cleared_kst": e.cleared_kst,
                         "linked_incidents": ",".join(linked)})
    out = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False, encoding="utf-8-sig")

    p14 = {"P01", "P02", "P03", "P04"}
    for name, g in out.groupby("config", sort=False):
        l_all = g["linked_incidents"] != ""
        l_14 = g["linked_incidents"].map(lambda s: bool(set(filter(None, s.split(","))) & p14))
        print(f"{name}: 진경고 {len(g)}건 | P01~P04 연결 {l_14.sum()} · 무관 {(~l_14).sum()} ({(~l_14).mean():.0%}) "
              f"| P01~P06 연결 {l_all.sum()} · 무관 {(~l_all).sum()} ({(~l_all).mean():.0%})")
        for e in g[l_all].itertuples():
            print(f"    {e.linked_incidents}: {e.pump} {e.reason} {e.raised_kst:%m-%d %H:%M}~"
                  f"{'진행 중' if pd.isna(e.cleared_kst) else f'{e.cleared_kst:%m-%d %H:%M}'}")


if __name__ == "__main__":
    main()
