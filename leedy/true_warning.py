"""경고 로그(warnings.jsonl*) → 진경고 로그.

규칙 (경고 단위 = 펌프 × 경고 사유, --unit pump 이면 펌프 단위)
- 구간(기본 KST 하루, --split 3,15 이면 03~15시·15~03시) 동안 해당 경고가 한 번이라도
  감지(raised/updated)되면 그 구간은 '울린 구간'.
- 진경고 꺼짐 상태: 울린 구간이 --days 개 연속이 되면, 그 마지막 구간 첫 감지 시각에 진경고 발생.
  중간에 한 구간이라도 안 울리면 연속 카운트는 0 으로 돌아간다.
  --window W 를 주면 대신 '최근 W 구간(가동 구간 기준) 중 울린 구간이 --days 개 이상'일 때
  (그 구간이 울린 구간일 때만) 발생. 해제되면 창을 비우고 다시 센다.
- 진경고 켜짐 상태: 울린 구간 → 유지. 안 울린 구간 → 일단 유지.
  안 울린 구간이 --grace 개 연속이면 그 다음 구간 시작 시각에 진경고 해제, 카운트 0.
  (하루 단위 예: 2·3·4일 울림 → 4일 첫 감지 때 발생 / 6일 안 울림 → 유지 / 7일 울림 → 유지 /
       8·9일 안 울림 → 10일 00:00 해제)
- 구간은 그 펌프가 가동한 구간만 센다 (--operating-days 표, 사이클 --min-cycles 개 이상).
  일요일·연휴처럼 안 돈 구간은 울린 구간도 안 울린 구간도 아니고 건너뛴다.
  안 돈 구간이라도 감지가 있으면 울린 구간으로 센다.

사용:
  python true_warning.py <warnings.jsonl 또는 폴더> [...] -o <출력폴더>
         [--operating-days operating_days.csv] [--min-cycles 100] [--split 3,15 | 6:30,12:30,18:30]
         [--days 3] [--grace 2] [--unit reason|pump] [--start YYYY-MM-DD] [--end YYYY-MM-DD]
  폴더를 주면 그 안의 warnings.jsonl* 를 모두 읽고, 완전히 같은 줄은 한 번만 쓴다.
  --operating-days 표는 operating_days.py 를 같은 --split 으로 만든 것을 준다.
  --start/--end 는 구간 시작 날짜 기준 (끝 날짜의 마지막 구간까지 포함).
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from operating_days import fmt_hour, parse_split, period_start

LEVEL_RANK = {"알림": 1, "주의": 2, "경고": 3}


def _files(inputs):
    for p in map(Path, inputs):
        yield from (sorted(p.glob("warnings.jsonl*")) if p.is_dir() else [p])


def load_detections(inputs, split):
    """raised/updated 한 줄 = 감지 1회. cleared 는 감지가 아니라 뺀다."""
    lines = set()
    for f in _files(inputs):
        with open(f, encoding="utf-8") as fh:
            lines.update(l.strip() for l in fh if l.strip())
    rows = []
    for line in lines:
        r = json.loads(line)
        if r.get("kind") != "pump" or r.get("event") not in ("raised", "updated"):
            continue
        rows.append({
            "ts": r["ts"], "pump": r["key"], "reason": r.get("reason"),
            "message": r.get("message"), "level": r.get("level"), "event": r["event"],
            "raw_time": r.get("time"),
        })
    df = pd.DataFrame(rows)
    df["ts_kst"] = pd.to_datetime(df.pop("ts"), utc=True).dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    df["period"] = period_start(df["ts_kst"], split)
    return df.sort_values("ts_kst").reset_index(drop=True)


def make_calendar(start, end, split):
    """start~end 날짜의 모든 구간 시작 시각 + 끝 다음 구간 하나(해제 시각 계산용)."""
    days = pd.date_range(start, end + pd.Timedelta(days=1), freq="D")
    starts = [d + pd.Timedelta(hours=b) for d in days for b in split]
    return starts[:-len(split)], starts[-len(split)]


def load_operating(path, min_cycles):
    """{pump: set(가동한 구간 시작 시각)}. 표가 없으면 None (모든 구간을 센다)."""
    if not path:
        return None
    t = pd.read_csv(path)
    col = "period" if "period" in t.columns else "date"
    t = t[t["n_cycles"] >= min_cycles]
    return {p: set(pd.to_datetime(g[col])) for p, g in t.groupby("pump")}


def run_state_machine(det, unit, n_needed, grace, calendar, after_end, op, window=None):
    """키별로 (가동한) 구간을 하나씩 넘기며 진경고 상태를 계산한다.

    window 가 없으면 n_needed 구간 연속, 있으면 최근 window 구간 중 울린 구간이 n_needed 개 이상일 때 발생
    (발생은 울린 구간에서만, 해제되면 창을 비운다). window == n_needed 면 연속 규칙과 같다."""
    from collections import deque
    key_cols = ["pump", "reason"] if unit == "reason" else ["pump"]
    nxt = dict(zip(calendar, calendar[1:] + [after_end]))
    events, periods, episodes = [], [], []

    for key, g in det.groupby(key_cols):
        key = key if isinstance(key, tuple) else (key,)
        key_d = dict(zip(key_cols, key))
        by_per = {p: x for p, x in g.groupby("period")}
        ran = op.get(key_d["pump"], set()) if op is not None else set(calendar)
        seq = [p for p in calendar if p in ran or p in by_per]

        active, streak, miss = False, 0, 0
        ep, streak_start = None, None
        hist = deque(maxlen=window) if window else None
        for per in seq:
            x = by_per.get(per)
            rang = x is not None
            first_ts = x["ts_kst"].iloc[0] if rang else None
            raised_now = False

            if not active and hist is not None:
                hist.append((per, rang))
                streak = sum(r for _, r in hist)
                streak_start = next((p for p, r in hist if r), None)
            if not active:
                if rang:
                    if hist is None:
                        streak += 1
                        streak_start = streak_start if streak > 1 else per
                    if streak >= n_needed:
                        active, miss, raised_now = True, 0, True
                        ep = {**key_d, "streak_start": streak_start, "raised_kst": first_ts,
                              "message_first": x["message"].iloc[0], "warn_periods": streak, "miss_periods": 0}
                        events.append({**key_d, "event": "true_raised", "ts_kst": first_ts,
                                       "streak_start": streak_start, "message": ep["message_first"]})
                elif hist is None:
                    streak, streak_start = 0, None
            elif rang:
                miss = 0
                ep["warn_periods"] += 1
            else:
                miss += 1
                ep["miss_periods"] += 1

            periods.append({**key_d, "period": per, "operating": int(per in ran), "rang": int(rang),
                            "n_detections": 0 if x is None else len(x),
                            "streak": streak if not active or raised_now else None,
                            "miss": miss if active else None, "true_warning": int(active)})

            if active and miss >= grace:
                cleared = nxt[per]
                events.append({**key_d, "event": "true_cleared", "ts_kst": cleared,
                               "streak_start": ep["streak_start"], "message": ep["message_first"]})
                episodes.append(_close(ep, g, cleared))
                active, streak, miss, ep, streak_start = False, 0, 0, None, None
                if hist is not None:
                    hist.clear()

        if active:
            episodes.append(_close(ep, g, None))

    return pd.DataFrame(events), pd.DataFrame(periods), pd.DataFrame(episodes)


def _close(ep, g, cleared):
    """연속 시작 구간부터 해제 전까지(진행 중이면 끝까지) 감지들로 에피소드 속성을 채운다."""
    ep = dict(ep)
    ep["cleared_kst"] = cleared
    ep["still_active"] = cleared is None
    x = g[g["period"] >= ep["streak_start"]]
    if cleared is not None:
        x = x[x["ts_kst"] < cleared]
    ep["last_detected_kst"] = x["ts_kst"].iloc[-1]
    ep["n_detections"] = len(x)
    ep["n_raw_warnings"] = x["raw_time"].nunique()
    ep["reasons"] = ";".join(sorted(x["reason"].dropna().unique()))
    lv = x["level"].dropna()
    ep["max_level"] = max(lv, key=lambda v: LEVEL_RANK.get(v, 0)) if len(lv) else None
    return ep


def pump_period_table(det, episodes, periods, calendar, op):
    """펌프별 가동 구간 · 원래 경고 울린 구간 · 진경고 켜진 구간 (사유가 여럿이어도 펌프-구간 하나로 센다)."""
    pumps = sorted(set(det["pump"]) | set(op or {}))
    cal = set(calendar)
    n_op = pd.Series({p: len(cal & op.get(p, set())) if op is not None else len(cal) for p in pumps})
    d = periods[periods["operating"] == 1]  # 비가동 구간 감지(일요일 잠깐 돈 것 등)는 상태 계산엔 쓰지만 비율에선 뺀다
    rang = d[d["rang"] == 1].groupby("pump")["period"].nunique()
    on = d[d["true_warning"] == 1].groupby("pump")["period"].nunique()
    raw = det.groupby("pump")["raw_time"].nunique()
    tw = episodes.groupby("pump").size() if len(episodes) else pd.Series(dtype=int)
    return pd.DataFrame({"op": n_op, "raw_warnings": raw, "warn": rang,
                         "true_warnings": tw, "true_on": on}).reindex(pumps).fillna(0).astype(int)


def _pct(n, d):
    return f"{n} ({n / d:.0%})" if d else str(n)


def _fmt_per(p, split):
    return f"{p:%Y-%m-%d}" if split == [0] else f"{p:%Y-%m-%d %H:%M}"


def summarize(det, episodes, periods, a, split, calendar, after_end, op):
    tab = pump_period_table(det, episodes, periods, calendar, op)
    tot = tab.sum()
    if split == [0]:
        u, per_desc = "일", "KST 하루(00~24시)"
    else:
        u = "구간"
        per_desc = " · ".join(f"{fmt_hour(b)}~{fmt_hour(split[(i + 1) % len(split)])}" for i, b in enumerate(split))
    if op is not None:
        all_op = set().union(*op.values())
        off = [p for p in calendar if p not in all_op]
        op_rule = (f"가동 {u}만 셈 (사이클 {a.min_cycles}개 이상, `{a.operating_days}`). "
                   f"기간 중 비가동 {u} {len(off)}개: {', '.join(_fmt_per(p, split)[5:] for p in off)}")
    else:
        op_rule = f"모든 {u}을 셈"
    lines = [
        "# 진경고 결과",
        "",
        f"- 입력: {', '.join(f'`{i}`' for i in a.inputs)}",
        f"- 기간: {calendar[0]:%Y-%m-%d %H:%M} ~ {after_end:%Y-%m-%d %H:%M} (KST, {u} {len(calendar)}개)",
        f"- {u}: {per_desc}. {op_rule}",
        f"- 경고 단위: {'펌프 × 경고 사유(reason)' if a.unit == 'reason' else '펌프'}",
        f"- 규칙: " + (f"최근 {a.window}{u} 중 {a.days}{u} 이상 울리면 발생" if a.window
                     else f"{a.days}{u} 연속 울리면 발생")
        + f", {a.grace}{u} 연속 안 울리면 그 다음 {u} 시작 시각에 해제",
        "",
        f"## 핵심 지표: 켜져 있던 {u} (펌프-{u})",
        "",
        f"건수는 진경고를 몇 조각으로 나눴는지에 따라 달라진다. 거르는 정도는 켜져 있던 {u}로 비교한다.",
        f"한 펌프에 사유가 여럿 켜져 있어도 그 펌프의 그 {u}은 하나로 센다.",
        "",
        f"- 가동 펌프-{u}: {tot.op}",
        f"- 원래 경고가 울린 펌프-{u}: {_pct(tot.warn, tot.op)}",
        f"- 진경고가 켜진 펌프-{u}: {_pct(tot.true_on, tot.op)}",
        f"- 건수: 원래 경고 {tot.raw_warnings}건 → 진경고 {tot.true_warnings}건"
        f" (기간 끝까지 진행 중 {int(episodes['still_active'].sum()) if len(episodes) else 0}건)",
        "",
        "## 펌프별",
        "",
        f"| pump | 가동 {u} | 원래 경고 울린 {u} | 진경고 켜진 {u} | 원래 경고 건수 | 진경고 건수 |",
        "|---|---|---|---|---|---|",
        *[f"| {p} | {r.op} | {_pct(r.warn, r.op)} | {_pct(r.true_on, r.op)} | "
          f"{r.raw_warnings} | {r.true_warnings} |" for p, r in tab.iterrows()],
        f"| **합계** | {tot.op} | {_pct(tot.warn, tot.op)} | {_pct(tot.true_on, tot.op)} | "
        f"{tot.raw_warnings} | {tot.true_warnings} |",
        "",
    ]
    if len(episodes):
        lines += ["## 진경고 목록", "",
                  f"| id | pump | reason | 연속 시작 {u} | 발생 | 해제 | 울린 {u} | 안 울린 {u} | 원래 경고 수 | 최고 등급 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for _, e in episodes.iterrows():
            cl = "진행 중" if e["still_active"] else e["cleared_kst"].strftime("%Y-%m-%d %H:%M")
            lines.append(f"| {e['true_id']} | {e['pump']} | {e['reason'] if a.unit == 'reason' else e['reasons']} | "
                         f"{_fmt_per(e['streak_start'], split)} | {e['raised_kst']:%Y-%m-%d %H:%M} | {cl} | "
                         f"{e['warn_periods']} | {e['miss_periods']} | {e['n_raw_warnings']} | {e['max_level']} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--out-dir", required=True)
    ap.add_argument("--operating-days")
    ap.add_argument("--min-cycles", type=int, default=100)
    ap.add_argument("--split", help="구간 경계 시각, 예: 3,15 (없으면 하루 단위)")
    ap.add_argument("--days", type=int, default=3, help="발생에 필요한 연속 구간 수")
    ap.add_argument("--grace", type=int, default=2, help="해제에 필요한 연속 미감지 구간 수")
    ap.add_argument("--window", type=int, help="주면 '최근 window 구간 중 --days 구간 이상 울리면 발생'")
    ap.add_argument("--unit", choices=["reason", "pump"], default="reason")
    ap.add_argument("--start")
    ap.add_argument("--end")
    a = ap.parse_args()
    split = parse_split(a.split)

    det = load_detections(a.inputs, split)
    start = pd.Timestamp(a.start) if a.start else det["period"].min().normalize()
    end = pd.Timestamp(a.end) if a.end else det["period"].max().normalize()
    calendar, after_end = make_calendar(start, end, split)
    det = det[det["period"].isin(set(calendar))]
    op = load_operating(a.operating_days, a.min_cycles)
    events, periods, episodes = run_state_machine(det, a.unit, a.days, a.grace, calendar, after_end, op, a.window)

    if len(episodes):
        episodes = episodes.sort_values("raised_kst").reset_index(drop=True)
        episodes.insert(0, "true_id", [f"T{i + 1:04d}" for i in range(len(episodes))])
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "true_warnings.jsonl", "w", encoding="utf-8") as f:
        for r in events.sort_values("ts_kst").to_dict("records") if len(events) else []:
            r["ts_kst"] = r["ts_kst"].strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            r["streak_start"] = r["streak_start"].strftime("%Y-%m-%d %H:%M")
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    episodes.to_csv(out / "true_warning_episodes.csv", index=False, encoding="utf-8-sig")
    periods.to_csv(out / "true_warning_periods.csv", index=False, encoding="utf-8-sig")
    (out / "summary.md").write_text(summarize(det, episodes, periods, a, split, calendar, after_end, op), encoding="utf-8")
    n_raw = det.groupby("pump")["raw_time"].nunique().sum()
    print(f"원래 경고 {n_raw}건 → 진경고 {len(episodes)}건 → {out}")


if __name__ == "__main__":
    main()
