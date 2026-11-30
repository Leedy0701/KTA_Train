"""진경고 규칙 평가 — 사건을 늘리고(재생 로그) 무작위 기준선과 비교한다.

데이터 소스 (경고 로그 · 기간 · 평가 사건)
- 운영  : warning/predictive_warnings, 10-15 ~ 11-15, P01~P04 (+참고 P05·P06)
- 재생09: backend/leedytest/data/replay_0914_1015, 09-14 ~ 10-15, P09~P12
- 재생10: leedy/data/replay_1010_1119 (10-10 ~ 11-19 재생), P01~P04 (+참고 P05·P06)
          (P07 09-13·P08 09-14 은 기준 시각이 재생 시작 전이라 뺀다)
규칙: sweep_split(연속, 분할 6종 × 2~4일) + sweep_window(3구간, 최근 W일 중 M구간 이상).
지표 (펌프 × 사유 기본)
- 탐지: 고장 - --before-h 에 관련 디바이스(device_key PUMP + HEAD 소속 펌프) 진경고가 켜져 있음
- 무작위 기대 탐지: 같은 펌프 묶음에 기준 시각만 무작위(그 소스 기간의 가동일 07~23시)로 넣었을 때 탐지 확률의 합
- 개선 = 실제 탐지 - 무작위 기대 탐지
- 무관 진경고: 어떤 사건(참고 사건 포함)에도 연결되지 않은 진경고 건수 (두 소스 합)

사용: python eval_rules.py [--sources 운영,재생09] [--before-h 48] [--unit reason|pump] -o eval
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from incident_true_check import LABELS, PUMP_SETTINGS, device_pumps
from operating_days import parse_split, period_start
from sweep_split import SPLITS, WARN_DIR, cycle_starts, operating_sets
from true_warning import load_detections, make_calendar, run_state_machine

HERE = Path(__file__).resolve().parent
REPLAY_DIR = HERE.parent / "model_review_1103/backend/leedytest/data/replay_0914_1015"
SOURCES = {
    "운영": {"dir": WARN_DIR, "start": "2026-10-15", "end": "2026-11-15",
             "main": ["P01", "P02", "P03", "P04"], "ref": ["P05", "P06"],
             "rand": ("2026-10-17", "2026-11-14")},
    "재생09": {"dir": REPLAY_DIR, "start": "2026-09-14", "end": "2026-10-15",
               "main": ["P09", "P10", "P11", "P12"], "ref": [],
               "rand": ("2026-09-16", "2026-10-14")},
    # 운영 로그 시작(10-15 18:58) 제약을 없애려고 받은 원시 데이터로 10-10 부터 다시 뽑은 것
    "재생10": {"dir": HERE / "data/replay_1010_1119", "start": "2026-10-10", "end": "2026-11-19",
               "main": ["P01", "P02", "P03", "P04"], "ref": ["P05", "P06"],
               "rand": ("2026-10-12", "2026-11-18")},
}
WINDOW_SPLIT = "6:30,12:30,18:30"


def rules():
    for name, s in SPLITS.items():
        k = len(parse_split(s))
        for n in range(2 * k, 4 * k + 1):
            yield {"rule": "연속", "split": name, "s": s, "n": n, "window": None,
                   "label": f"{name} · {n}구간 연속 ({n / k:.2f}일)"}
    for wd in (2, 3, 4):
        w = 3 * wd
        for m in range(1, w):  # m == w 는 연속 규칙과 같아서 뺀다
            yield {"rule": "창", "split": "3구간 06:30·12:30·18:30", "s": WINDOW_SPLIT, "n": m, "window": w,
                   "label": f"3구간 · {wd}일({w}구간) 중 {m}구간 이상"}


def random_times(cyc, lo, hi, n, rng):
    tot = cyc.groupby(cyc["ts"].dt.normalize()).size()
    days = [d for d in tot[tot >= 500].index if pd.Timestamp(lo) <= d <= pd.Timestamp(hi)]
    return np.array([np.datetime64(d + pd.Timedelta(minutes=int(m)))
                     for d, m in zip(rng.choice(days, n), rng.integers(7 * 60, 23 * 60, n))])


def active_at(eps, pumps, t):
    e = eps[eps["pump"].isin(pumps)]
    if e.empty:
        return np.zeros(len(t), bool)
    r = e["raised_kst"].values[:, None]
    c = e["cleared_kst"].fillna(pd.Timestamp("2100-01-01")).values[:, None]
    return ((r <= t[None, :]) & (c > t[None, :])).any(axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", choices=["reason", "pump"], default="reason")
    ap.add_argument("--grace", type=int, default=2)
    ap.add_argument("--before-h", type=float, default=24)
    ap.add_argument("--n-random", type=int, default=2000)
    ap.add_argument("--sources", default="운영,재생09", help="쉼표 목록: 운영, 재생09, 재생10")
    ap.add_argument("-o", "--out-dir", default="eval")
    a = ap.parse_args()

    with open(PUMP_SETTINGS, encoding="utf-8") as f:
        heads = {k: v["head"] for k, v in json.load(f)["pumps"].items()}
    lab = pd.read_csv(LABELS, encoding="utf-8-sig").set_index("incident_id")
    cyc = cycle_starts()
    rng = np.random.default_rng(0)
    src = {}
    for name in a.sources.split(","):
        s = SOURCES[name]
        inc = {i: (np.datetime64(pd.Timestamp(lab.loc[i, "start_dt"]) - pd.Timedelta(hours=a.before_h)),
                   device_pumps(lab.loc[i, "device_key"], heads)) for i in s["main"] + s["ref"]}
        src[name] = {**s, "det": load_detections([s["dir"]], [0]), "inc": inc,
                     "rand_t": random_times(cyc, *s["rand"], a.n_random, rng)}
        print(f"{name}: 감지 {len(src[name]['det'])}줄", flush=True)

    op_cache, rows = {}, []
    for r in rules():
        split = parse_split(r["s"])
        if r["s"] not in op_cache:
            op_cache[r["s"]] = operating_sets(cyc, split, 500, 10)
        op = op_cache[r["s"]]
        out = {k: v for k, v in r.items() if k != "s"}
        obs = exp = unlinked = n_true = 0
        hits = []
        for name, s in src.items():
            det = s["det"].copy()
            det["period"] = period_start(det["ts_kst"], split)
            cal, after = make_calendar(pd.Timestamp(s["start"]), pd.Timestamp(s["end"]), split)
            det = det[det["period"].isin(set(cal))]
            _, _, eps = run_state_machine(det, a.unit, r["n"], a.grace, cal, after, op, r["window"])
            n_true += len(eps)
            linked = np.zeros(len(eps), bool)
            for i, (cut, pumps) in s["inc"].items():
                if len(eps):
                    on = (eps["pump"].isin(pumps) & (eps["raised_kst"] <= cut)
                          & (eps["cleared_kst"].isna() | (eps["cleared_kst"] > cut))).values
                    linked |= on
                else:
                    on = np.zeros(0, bool)
                if i in s["main"]:
                    p = active_at(eps, pumps, s["rand_t"]).mean() if len(eps) else 0.0
                    out[f"{i}_obs"], out[f"{i}_rand"] = int(on.any()), round(p, 3)
                    obs += int(on.any())
                    exp += p
                    if on.any():
                        hits.append(i)
            unlinked += int((~linked).sum())
        out.update({"detected": obs, "expected_random": round(exp, 2), "lift": round(obs - exp, 2),
                    "detected_ids": ",".join(hits), "n_true": n_true, "unlinked": unlinked})
        rows.append(out)
        print(f"{r['label']}: 탐지 {obs}/{sum(len(x['main']) for x in src.values())} [{out['detected_ids']}] 무작위 {exp:.2f} 개선 {obs - exp:+.2f} "
              f"| 진경고 {n_true} 무관 {unlinked}", flush=True)

    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    ids = [i for x in src.values() for i in x["main"]]

    def pval(ps, k):
        dist = np.array([1.0])
        for p in ps:
            dist = np.convolve(dist, [1 - p, p])
        return dist[k:].sum()
    out["p_value"] = [round(pval([r[f"{i}_rand"] for i in ids], int(r["detected"])), 3) for _, r in out.iterrows()]
    tag = f"{a.unit}_{int(a.before_h)}h_{a.sources.replace(',', '+')}"
    out.to_csv(od / f"eval_{tag}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
