"""사건(labels_incidents.csv) 전후에 경고 로그·진경고 로그가 원인 쪽 경고를 냈는지 본다.

사건마다
- 원인 펌프: expected_reasons 괄호 안 펌프 (없으면 device_key 의 PUMP_xx)
- 관련 펌프: 원인 펌프 + 같은 헤드·슬롯 짝 (POL↔ISO, pump_settings 의 head·slot)
- 기대 사유: expected_reasons 의 pump_* 토큰 (head_resistance_* 같은 * 허용).
  기대 사유 적중은 원인 펌프에서만 센다 (짝 펌프에 같은 사유가 떠도 원인 쪽이 아님)
- 조치 뒤 지속: 창 안 경고의 (펌프, 사유)가 작업 시작 +--after-skip-h ~ +--after-h 시간에도 감지되면
  '조치 뒤에도 계속' — 조치로 원인이 없어졌다면 그 경고는 원인을 본 게 아니다
- 창: 작업 시작 전 --lookback-days 일 ~ 작업 시작
을 잡고, 그 창 안의 원래 경고(감지)와 작업 시각에 켜져 있던 진경고를 사유별로 정리한다.

사용: python incident_check.py --ids P01,P02,P03,P04 -o incident_check
"""
import argparse
import fnmatch
import json
import re
from pathlib import Path

import pandas as pd

from true_warning import load_detections

ROOT = Path(__file__).resolve().parents[1]
MR = ROOT / "model_review_1103"
LABELS = MR / "pump_check" / "labels_incidents.csv"
WARN_DIR = MR / "warning" / "predictive_warnings"
PUMP_SETTINGS = MR / "backend" / "models" / "pump_cycle" / "pump_settings.json"
TRUE_RUNS = {  # 이름: (진경고 에피소드 csv, 설명)
    "day": (Path(__file__).parent / "true_warnings/by_reason/true_warning_episodes.csv", "하루·3일 연속"),
    "half": (Path(__file__).parent / "true_warnings_half/by_reason/true_warning_episodes.csv", "반나절·6구간 연속"),
}


def slot_of():
    with open(PUMP_SETTINGS, encoding="utf-8") as f:
        return {k: (v["head"], v["slot"]) for k, v in json.load(f)["pumps"].items()}


def incident_targets(row, slots):
    exp = str(row["expected_reasons"])
    paren = re.findall(r"\(([^)]*)\)", exp)
    targets = {x.strip() for grp in paren for x in re.split(r"[·,\s]+", grp) if re.fullmatch(r"[PI]\d", x.strip())}
    if not targets:
        targets = {k[5:] for k in row["device_key"].split("|") if k.startswith("PUMP_")}
    pumps = targets | {p for p, hs in slots.items() if hs in {slots[t] for t in targets}}
    pats = re.findall(r"pump_[a-z_]+\*?", exp)
    return sorted(targets), sorted(pumps), pats


def matches(reason, pats):
    return any(fnmatch.fnmatch(reason, p) for p in pats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="P01,P02,P03,P04")
    ap.add_argument("--lookback-days", type=int, default=7)
    ap.add_argument("--after-skip-h", type=float, default=2)
    ap.add_argument("--after-h", type=float, default=72)
    ap.add_argument("-o", "--out-dir", default="incident_check")
    a = ap.parse_args()

    slots = slot_of()
    lab = pd.read_csv(LABELS, encoding="utf-8-sig")
    lab = lab[lab["incident_id"].isin(a.ids.split(","))]
    det = load_detections([WARN_DIR], [0])
    trues = {k: pd.read_csv(p, parse_dates=["raised_kst", "cleared_kst"]) for k, (p, _) in TRUE_RUNS.items()}

    rows, ep_rows = [], []
    for _, r in lab.iterrows():
        t0 = pd.Timestamp(r["start_dt"])
        w0 = t0 - pd.Timedelta(days=a.lookback_days)
        targets, pumps, pats = incident_targets(r, slots)
        win = det[det["pump"].isin(pumps) & (det["ts_kst"] >= w0) & (det["ts_kst"] < t0)]
        aft = det[det["pump"].isin(pumps) & (det["ts_kst"] >= t0 + pd.Timedelta(hours=a.after_skip_h))
                  & (det["ts_kst"] < t0 + pd.Timedelta(hours=a.after_h))]
        aft_keys = set(aft[["pump", "reason"]].itertuples(index=False, name=None))
        is_hit = lambda p, x: p in targets and matches(str(x), pats)

        # 창 안 원래 경고 — (pump, raw_time) 하나가 한 건
        for (p, rt), g in win.groupby(["pump", "raw_time"]):
            reasons = sorted(g["reason"].dropna().unique())
            ep_rows.append({
                "incident_id": r["incident_id"], "pump": p,
                "warning_onset_kst": pd.to_datetime(rt, utc=True).tz_convert("Asia/Seoul").tz_localize(None),
                "first_in_window": g["ts_kst"].min(), "last_in_window": g["ts_kst"].max(),
                "hours_before_incident": round((t0 - g["ts_kst"].max()).total_seconds() / 3600, 1),
                "n_detections": len(g), "reasons": ";".join(reasons),
                "cause_pump": p in targets,
                "expected_reason_hit": any(is_hit(p, x) for x in reasons),
                "continues_after_work": ";".join(x for x in reasons if (p, x) in aft_keys),
                "message_last": g["message"].iloc[-1],
            })

        hit = win[[is_hit(p, x) for p, x in zip(win["pump"], win["reason"])]]
        out = {
            "incident_id": r["incident_id"], "start_dt": t0, "설비상세": r["설비상세"],
            "cause_pumps": ";".join(targets), "pumps": ";".join(pumps),
            "expected": ";".join(pats) or "(펌프 사유 없음)",
            "window": f"{w0:%m-%d %H:%M} ~ {t0:%m-%d %H:%M}",
            "n_warnings_window": win.groupby(["pump", "raw_time"]).ngroups,
            "reasons_window": "; ".join(f"{p}:{x}({n})" for (p, x), n in
                                        win.groupby(["pump", "reason"]).size().items()),
            "expected_hit_n": len(hit),
            "expected_hit_last": hit["ts_kst"].max() if len(hit) else None,
            "expected_hit_continues_after": ";".join(sorted({f"{p}:{x}" for p, x in
                                                             set(hit[["pump", "reason"]].itertuples(index=False, name=None)) & aft_keys})),
            "expected_ever_in_log": ";".join(sorted({f"{p}:{x}" for p, x in det[["pump", "reason"]].drop_duplicates()
                                                     .itertuples(index=False) if is_hit(p, x)})),
        }
        for k, t in trues.items():
            on = t[t["pump"].isin(pumps) & (t["raised_kst"] <= t0)
                   & (t["cleared_kst"].isna() | (t["cleared_kst"] > t0))]
            out[f"true_{k}_active"] = "; ".join(f"{x.true_id} {x.pump}:{x.reason} (발생 {x.raised_kst:%m-%d %H:%M})"
                                                for x in on.itertuples()) or "없음"
            out[f"true_{k}_expected_hit"] = any(is_hit(p, x) for p, x in zip(on["pump"], on["reason"]))
        rows.append(out)

    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(od / "incident_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ep_rows).sort_values(["incident_id", "pump", "warning_onset_kst"]).to_csv(
        od / "incident_window_warnings.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 250, "display.max_colwidth", 200):
        for o in rows:
            print("\n".join(f"{k}: {v}" for k, v in o.items()), "\n")
        print(pd.DataFrame(ep_rows).drop(columns=["message_last"]).to_string())


if __name__ == "__main__":
    main()
