"""사건 고장 하루 전(start_dt - 24h)까지 관련 디바이스에 진경고가 있었는지.

관련 디바이스 = labels_incidents.csv device_key 의 PUMP_xx + HEAD_HDn 에 속한 펌프 전부.
진경고 = 발생 시각이 start_dt - 24h 이전인 것. 그 시점에 켜져 있었는지도 같이 적는다.

사용: python incident_true_check.py --ids P01,P02,P03,P04 -o incident_check/true_warning_1day_before.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
MR = HERE.parent / "model_review_1103"
LABELS = MR / "pump_check" / "labels_incidents.csv"
PUMP_SETTINGS = MR / "backend" / "models" / "pump_cycle" / "pump_settings.json"
RUNS = {
    "하루·3일": HERE / "true_warnings/by_reason/true_warning_episodes.csv",
    "반나절·6구간": HERE / "true_warnings_half/by_reason/true_warning_episodes.csv",
    "3구간·9구간": HERE / "true_warnings_third/by_reason/true_warning_episodes.csv",
}


def device_pumps(device_key, heads):
    keys = device_key.split("|")
    pumps = {k[5:] for k in keys if k.startswith("PUMP_")}
    hd = {k[5:] for k in keys if k.startswith("HEAD_")}
    return sorted(pumps | {p for p, h in heads.items() if h in hd})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="P01,P02,P03,P04")
    ap.add_argument("--before-h", type=float, default=24)
    ap.add_argument("-o", "--out", default="incident_check/true_warning_1day_before.csv")
    a = ap.parse_args()

    with open(PUMP_SETTINGS, encoding="utf-8") as f:
        heads = {k: v["head"] for k, v in json.load(f)["pumps"].items()}
    lab = pd.read_csv(LABELS, encoding="utf-8-sig")
    lab = lab[lab["incident_id"].isin(a.ids.split(","))]
    runs = {k: pd.read_csv(p, parse_dates=["raised_kst", "cleared_kst"]) for k, p in RUNS.items()}

    rows = []
    for _, r in lab.iterrows():
        t0 = pd.Timestamp(r["start_dt"])
        cut = t0 - pd.Timedelta(hours=a.before_h)
        pumps = device_pumps(r["device_key"], heads)
        for run, t in runs.items():
            hit = t[t["pump"].isin(pumps) & (t["raised_kst"] <= cut)]
            base = {"incident_id": r["incident_id"], "start_dt": t0, "cutoff": cut,
                    "device_key": r["device_key"], "pumps": ";".join(pumps), "run": run}
            if hit.empty:
                rows.append({**base, "true_id": None})
            for x in hit.itertuples():
                on_cut = pd.isna(x.cleared_kst) or x.cleared_kst > cut
                rows.append({**base, "true_id": x.true_id, "pump": x.pump, "reason": x.reason,
                             "raised_kst": x.raised_kst, "cleared_kst": x.cleared_kst,
                             "active_at_cutoff": on_cut,
                             "active_at_start": pd.isna(x.cleared_kst) or x.cleared_kst > t0})
    out = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(out.drop(columns=["device_key", "start_dt"]).to_string(index=False))


if __name__ == "__main__":
    main()
