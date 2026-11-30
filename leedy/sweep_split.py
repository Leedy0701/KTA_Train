"""시간 분할 × 연속 횟수 조합별로 진경고를 다시 계산하고, 사건 탐지와 진경고 양을 비교한다.

- 연속 횟수: 하루 구간 수 k 일 때 2k ~ 4k (2~4일). 해제는 기존 로직 (--grace 구간 연속 미감지).
- 탐지(사건별): 고장 시각 - 24h 에 관련 디바이스(device_key 의 PUMP + HEAD 소속 펌프) 진경고가 켜져 있음.
- 진경고 양: 가동 펌프-구간 중 진경고가 켜진 비율 (사유가 여럿이어도 펌프-구간 하나).
- 가동 구간: 공장 가동일(그날 전 펌프 사이클 합 >= --plant-min) 안에서 그 펌프 사이클 >= --pump-min.
  분할마다 구간 길이가 달라 사이클 수 문턱을 따로 정하지 않으려고 이렇게 둔다.

사용: python sweep_split.py [--warn-dir <폴더>] [--start ..] [--end ..] [--unit reason|pump] [--ids P01,P02,P03,P04] -o sweep
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from incident_true_check import LABELS, PUMP_SETTINGS, device_pumps
from operating_days import PUMPS, parse_split, period_start
from true_warning import load_detections, make_calendar, run_state_machine

HERE = Path(__file__).resolve().parent
RAW_DIRS = [HERE.parent / "model_review_1103/backend/leedytest/data/pump_raw",
            HERE.parent / "model_review_1103/backend/leedytest/data/pump_raw_pre"]
WARN_DIR = HERE.parent / "model_review_1103/warning/predictive_warnings"
CYCLE_CACHE = HERE / "cache" / "cycle_starts.pkl"

SPLITS = {  # 이름: 경계 시각
    "1구간 00:00": "0",
    "2구간 03:00·15:00": "3,15",
    "2구간 06:30·15:30 (주·야간 교대)": "6:30,15:30",
    "3구간 06:30·12:30·18:30": "6:30,12:30,18:30",
    "4구간 06:30·11:10·15:30·19:50 (식사·교대)": "6:30,11:10,15:30,19:50",
    "8구간 근무 구간 (operation.json shifts)": "6:30,8:55,11:10,13:35,15:30,17:35,19:50,22:15",
}


def cycle_starts():
    """원시 CSV → (pump, ts) 사이클 시작 시각. 처음 한 번만 읽고 캐시."""
    if CYCLE_CACHE.exists():
        return pd.read_pickle(CYCLE_CACHE)
    files = {}
    for d in RAW_DIRS:
        for f in sorted(d.glob("????-??-??.csv")):
            files.setdefault(f.stem, f)
    parts = []
    for stem in sorted(files):
        cols = ["Time"] + [f"Pump_BuildUp_{p}" for p in PUMPS]
        df = pd.read_csv(files[stem], usecols=cols, encoding="utf-8-sig")
        ts = pd.to_datetime(df["Time"], format="ISO8601")
        for p in PUMPS:
            on = (df[f"Pump_BuildUp_{p}"] > 0).astype(int)
            rise = on.diff().fillna(on.iloc[0]) == 1
            parts.append(pd.DataFrame({"pump": p, "ts": ts[rise].values}))
        print("cycles", stem, flush=True)
    out = pd.concat(parts, ignore_index=True)
    CYCLE_CACHE.parent.mkdir(exist_ok=True)
    out.to_pickle(CYCLE_CACHE)
    return out


def operating_sets(cyc, split, plant_min, pump_min):
    day_tot = cyc.groupby(cyc["ts"].dt.normalize()).size()
    op_days = set(day_tot[day_tot >= plant_min].index)
    c = cyc.assign(period=period_start(cyc["ts"], split))
    n = c.groupby(["pump", "period"]).size()
    n = n[n >= pump_min].reset_index()
    n = n[n["period"].dt.normalize().isin(op_days)]  # 자정을 넘는 구간은 시작 시각의 날짜로 본다
    return {p: set(g["period"]) for p, g in n.groupby("pump")}


def evaluate(det_raw, split, n_needed, grace, unit, op, start, end, incidents, window=None):
    det = det_raw.copy()
    det["period"] = period_start(det["ts_kst"], split)
    calendar, after_end = make_calendar(start, end, split)
    det = det[det["period"].isin(set(calendar))]
    _, periods, eps = run_state_machine(det, unit, n_needed, grace, calendar, after_end, op, window)
    d = periods[periods["operating"] == 1]
    n_op = sum(len(set(calendar) & op.get(p, set())) for p in PUMPS)
    on = d[d["true_warning"] == 1][["pump", "period"]].drop_duplicates()
    res = {"n_true": len(eps), "on_pump_periods": len(on), "op_pump_periods": n_op,
           "on_ratio": len(on) / n_op}
    for iid, (cut, pumps) in incidents.items():
        hit = eps[eps["pump"].isin(pumps) & (eps["raised_kst"] <= cut)
                  & (eps["cleared_kst"].isna() | (eps["cleared_kst"] > cut))] if len(eps) else eps
        res[iid] = ";".join(f"{x.pump}:{x.reason if unit == 'reason' else x.reasons}" for x in hit.itertuples()) or ""
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warn-dir", default=str(WARN_DIR), help="warnings.jsonl* 가 있는 폴더 (재생 결과 폴더도 됨)")
    ap.add_argument("--unit", choices=["reason", "pump"], default="reason")
    ap.add_argument("--ids", default="P01,P02,P03,P04")
    ap.add_argument("--ref-ids", default="P05,P06", help="순위에는 안 쓰고 참고로만 보는 사건")
    ap.add_argument("--grace", type=int, default=2)
    ap.add_argument("--before-h", type=float, default=24)
    ap.add_argument("--plant-min", type=int, default=500)
    ap.add_argument("--pump-min", type=int, default=10)
    ap.add_argument("--start", default="2026-10-15")
    ap.add_argument("--end", default="2026-11-15")
    ap.add_argument("-o", "--out-dir", default="sweep")
    a = ap.parse_args()

    with open(PUMP_SETTINGS, encoding="utf-8") as f:
        heads = {k: v["head"] for k, v in json.load(f)["pumps"].items()}
    lab = pd.read_csv(LABELS, encoding="utf-8-sig").set_index("incident_id")
    ids, ref_ids = a.ids.split(","), [x for x in a.ref_ids.split(",") if x]
    incidents = {i: (pd.Timestamp(lab.loc[i, "start_dt"]) - pd.Timedelta(hours=a.before_h),
                     device_pumps(lab.loc[i, "device_key"], heads)) for i in ids + ref_ids}

    cyc = cycle_starts()
    det_raw = load_detections([a.warn_dir], [0])
    start, end = pd.Timestamp(a.start), pd.Timestamp(a.end)

    rows = []
    for name, s in SPLITS.items():
        split = parse_split(s)
        k = len(split)
        op = operating_sets(cyc, split, a.plant_min, a.pump_min)
        for n in range(2 * k, 4 * k + 1):
            r = evaluate(det_raw, split, n, a.grace, a.unit, op, start, end, incidents)
            r = {"split": name, "per_day": k, "n_consec": n, "days": round(n / k, 2), **r}
            r["detected"] = sum(bool(r[i]) for i in ids)
            r["detected_ids"] = ",".join(i for i in ids if r[i])
            r["ref_detected_ids"] = ",".join(i for i in ref_ids if r[i])
            rows.append(r)
            print(f"{name} n={n} ({r['days']}일): 탐지 {r['detected']}/{len(ids)} [{r['detected_ids']}] "
                  f"켜짐 {r['on_ratio']:.1%} 진경고 {r['n_true']}건 | 참고 [{r['ref_detected_ids']}]", flush=True)

    out = pd.DataFrame(rows)
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    out.to_csv(od / f"sweep_{a.unit}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
