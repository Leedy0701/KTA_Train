"""3구간 분할에서 '최근 W일(=3W 구간) 중 M구간 이상 울리면 진경고' 조합 비교.

- 분할: 06:30·12:30·18:30 (하루 3구간). 창 W = 2·3·4일 = 6·9·12 가동 구간, M = 1 ~ 창 크기.
- 해제: 기존 로직 (--grace 구간 연속 미감지 → 다음 구간 시작). 해제되면 창을 비우고 다시 센다.
- 탐지·진경고 켜진 비율·가동 구간 정의는 sweep_split.py 와 같다.

사용: python sweep_window.py [--warn-dir <폴더>] [--unit reason|pump] -o sweep_window
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from incident_true_check import LABELS, PUMP_SETTINGS, device_pumps
from operating_days import parse_split
from sweep_split import WARN_DIR, cycle_starts, evaluate, operating_sets
from true_warning import load_detections

SPLIT = "6:30,12:30,18:30"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warn-dir", default=str(WARN_DIR))
    ap.add_argument("--unit", choices=["reason", "pump"], default="reason")
    ap.add_argument("--ids", default="P01,P02,P03,P04")
    ap.add_argument("--ref-ids", default="P05,P06")
    ap.add_argument("--window-days", default="2,3,4")
    ap.add_argument("--grace", type=int, default=2)
    ap.add_argument("--before-h", type=float, default=24)
    ap.add_argument("--plant-min", type=int, default=500)
    ap.add_argument("--pump-min", type=int, default=10)
    ap.add_argument("--start", default="2026-10-15")
    ap.add_argument("--end", default="2026-11-15")
    ap.add_argument("-o", "--out-dir", default="sweep_window")
    a = ap.parse_args()

    with open(PUMP_SETTINGS, encoding="utf-8") as f:
        heads = {k: v["head"] for k, v in json.load(f)["pumps"].items()}
    lab = pd.read_csv(LABELS, encoding="utf-8-sig").set_index("incident_id")
    ids, ref_ids = a.ids.split(","), [x for x in a.ref_ids.split(",") if x]
    incidents = {i: (pd.Timestamp(lab.loc[i, "start_dt"]) - pd.Timedelta(hours=a.before_h),
                     device_pumps(lab.loc[i, "device_key"], heads)) for i in ids + ref_ids}

    split = parse_split(SPLIT)
    k = len(split)
    op = operating_sets(cycle_starts(), split, a.plant_min, a.pump_min)
    det_raw = load_detections([a.warn_dir], [0])
    start, end = pd.Timestamp(a.start), pd.Timestamp(a.end)

    rows = []
    for wd in map(int, a.window_days.split(",")):
        w = wd * k
        for m in range(1, w + 1):
            r = evaluate(det_raw, split, m, a.grace, a.unit, op, start, end, incidents, window=w)
            r = {"window_days": wd, "window": w, "min_hits": m, **r}
            r["detected"] = sum(bool(r[i]) for i in ids)
            r["detected_ids"] = ",".join(i for i in ids if r[i])
            r["ref_detected_ids"] = ",".join(i for i in ref_ids if r[i])
            rows.append(r)
            print(f"{wd}일({w}구간) 중 {m}구간 이상: 탐지 {r['detected']}/{len(ids)} [{r['detected_ids']}] "
                  f"켜짐 {r['on_ratio']:.1%} 진경고 {r['n_true']}건 | 참고 [{r['ref_detected_ids']}]", flush=True)

    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(od / f"sweep_window_{a.unit}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
