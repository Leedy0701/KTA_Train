"""추출한 90태그 일별 CSV 를 운영 펌프 모델에 그대로 흘려 경고를 뽑는다.

    python model_review_1103/backend/leedytest/run_pump_replay.py              # 헤드 짝 7개 병렬 (기본)
    python model_review_1103/backend/leedytest/run_pump_replay.py --serial     # 14대 한 프로세스 (운영과 완전히 같음, 약 10시간)
    python model_review_1103/backend/leedytest/run_pump_replay.py --start 2026-10-01 --end 2026-10-03 --out data/replay_test

입력: leedytest/data/pump_raw/YYYY-MM-DD.csv (extract_pump_data.py). 행 하나 = 틱 하나 = live_data 하나.
모델: model_review_1103/backend 코드 그대로 (읽기만 한다). 진입점은 운영과 같은 PumpMonitor.check(live_data, now)
      — 전처리·채점·창 판정·진단·근무 단위 유지(hold)까지 전부 운영 코드. 근무표는 model_review_1103/shared/operation.json.

재생이라 바꾼 것 (판정에는 영향 없음)
- ActiveFaultRegistry.touch 가 최초 발생 시각(time)을 벽시계(time.time)로 찍는다 → 재생 시각으로 찍는 하위 클래스로 바꿔 끼운다.
- 판정 기록 보관 개수(cycles 2000, notified 200)를 무제한으로 바꾸고 하루마다 파일로 내보낸다.
- 운영의 재시작·진단 모드 공백은 데이터에 있는 만큼만 반영된다 (백엔드가 끊김 없이 돌았다고 가정).
- 병렬(기본): 같은 헤드 슬롯 POL·ISO 짝(P1·I1 … P7·I7)마다 PumpMonitor 하나. 펌프 사이에 오가는 상태는
  헤드 짝 묶기(같은 프로세스 안이라 그대로)와 "같은 시각 다른 펌프 n대도 같은 판정" 문구 꼬리(pump_diagnose COMMON_SUFFIX)뿐이라,
  판정·사유·경고 시각은 --serial 과 같고 그 문구 꼬리만 붙지 않는다.

출력 (--out, 기본 leedytest/data/replay/)
- warnings.jsonl          운영 warnings.jsonl 과 같은 형식의 경고 이벤트 (raised / updated / cleared) + ts_kst
- warning_episodes.csv    경고 한 건 = 한 행 (raised ~ cleared, 사유·문구·최고 등급)
- notifications.csv       사람에게 처음 간 진단 경보 (show=True — 펌프별 운영일 첫 알림)
- cycles/YYYY-MM-DD.csv.gz 사이클 판정 전부 (mode, 점수, 등급, zn_*, raw_* 원값)
- cycle_modes_by_pump.csv · summary.md · run_log.txt · parts/ (병렬 조각, 합친 뒤에도 남겨 둔다)
"""
import argparse
import contextlib
import io
import json
import pickle
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parents[1]                                       # model_review_1103
RAW_DIR = HERE / "data" / "pump_raw"
sys.path.insert(0, str(REVIEW))

from review_lib import backend                                 # noqa: E402

backend.use("v2.1")                                            # = model_review_1103/backend + shared/ (운영 코드)
with contextlib.redirect_stdout(io.StringIO()):
    from tools_yeji.Fault_Registry import ActiveFaultRegistry  # noqa: E402
    from tools_yeji.Pump_Monitor import PumpMonitor            # noqa: E402
    from tools_yeji.common.time_utils import to_utc_iso       # noqa: E402
    from tools_yeji.pump_models.pump_params import load_settings  # noqa: E402
    from tools_yeji.pump_models.pump_preprocess import add_baseline_features  # noqa: E402

ALL_PUMPS = [f"P{i}" for i in range(1, 8)] + [f"I{i}" for i in range(1, 8)]
GROUPS = [[f"P{i}", f"I{i}"] for i in range(1, 8)]             # 같은 헤드 슬롯 POL·ISO 짝
#: 사이클 원값 — 판정 기록에 raw_ 로 붙인다 (review_lib.replay.PUMP_RAW_KEYS + 사이클 플래그)
RAW_KEYS = ["SV_class", "Hz", "T_C", "mu_rel", "FT", "PT", "P0", "FT_Hz", "FT_SV", "Hz_SV", "K", "FT_e",
            "pump_resid", "r_phys", "t_self", "decel_half_sec", "release_half_sec", "ft_cv", "pt_std",
            "steady_src", "n_hz_levels", "duration_sec", "n_ticks", "t_end", "r_early", "dt_med",
            "flag_alarm", "flag_stopped", "flag_cadence"]
#: 이 필드가 바뀌면 updated 이벤트를 남긴다
WATCH = ("mse", "level", "cycle_level", "active", "reason", "message", "type", "device", "hold_until")
LEVEL_RANK = {"정상": 0, "주의": 1, "알림": 2}


class ReplayRegistry(ActiveFaultRegistry):
    """최초 발생 시각을 벽시계 대신 재생 시각으로 찍는다. 나머지는 운영 그대로."""
    clock = None

    def touch(self, key, **fields):
        if key not in self._active:
            self._active[key] = {"time": to_utc_iso(self.clock), **fields}
        else:
            self._active[key].update(fields)
        return self._active[key]


def make_monitor(pumps):
    with contextlib.redirect_stdout(io.StringIO()):
        mon = PumpMonitor(pumps)
    mon._faults = ReplayRegistry()
    rt = mon._rt
    rt.cycles = deque()                                        # 무제한 — 하루마다 비운다
    rt.notified = deque()
    rt._on_cycle = RawOnCycle(rt)
    return mon


class RawOnCycle:
    """운영 _on_cycle 을 그대로 부르고 사이클 원값(raw_*)만 기록에 덧붙인다. 클래스라 상태 저장(pickle)이 된다."""

    def __init__(self, rt):
        self.rt = rt

    def __call__(self, p, cy, t):
        rt = self.rt
        type(rt)._on_cycle(rt, p, cy, t)                       # 운영 코드 (클래스의 원래 메서드)
        f = add_baseline_features(cy, rt.base[p]) if cy.get("FT", 0) > 0 else cy
        rt.cycles[-1].update({f"raw_{k}": f.get(k) for k in RAW_KEYS})


def needed_tags(pumps):
    """이 펌프들이 읽는 열 (백엔드 별칭 이름 그대로 — CSV 열 이름)."""
    s = load_settings()
    out = set(s["alarm_tags"]) | {"Auto_Running_PL"}
    for p in pumps:
        pc = s["pumps"][p]
        out |= {f"Pump_BuildUp_{p}", f"g_s_SV_{p}", f"Hz_Out_{p}", f"Scale_Out___FT_{p}", f"Scale_Out___PT_{p}",
                f"TK_Temp_PV_{pc['tank']}", f"Shot_Injection_{pc['head']}_P{pc['slot']}"}
    return out


class EventLog:
    """PumpMonitor.check 출력(over 인 펌프)을 운영 warnings.jsonl 형식 이벤트로 바꾼다."""

    def __init__(self):
        self.lines = []                                        # 하루치 — 하루가 끝나면 파일로 쓰고 비운다
        self.prev = {}
        self.n = {"raised": 0, "updated": 0, "cleared": 0}

    def _write(self, t, event, key, s):
        rec = {"ts": to_utc_iso(t), "ts_kst": f"{t:%Y-%m-%d %H:%M:%S.%f}"[:-3], "event": event, "kind": "pump",
               "key": key, **s}
        self.lines.append(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self.n[event] += 1

    def update(self, t, out, diag_state=None):
        """diag_state: PumpDiagnoser.state — 진단에 쓴 창 피처 편차 중앙값(z)·사유 코드·사유별 증거(ev)를 경고에 붙인다."""
        cur = {p: s for p, s in out.items() if s and s.get("over")}
        if diag_state:
            for p, s in cur.items():
                st = diag_state.get(p)
                if st:
                    s["diag_code"] = st.get("code")
                    s["zn_med"] = {f: (round(float(v), 3) if v is not None and np.isfinite(v) else None)
                                   for f, v in (st.get("z") or {}).items()}
                    s["evidence"] = {k: round(float(v), 3) for k, v in (st.get("ev") or {}).items()}
        for p, s in cur.items():
            old = self.prev.get(p)
            if old is None:
                self._write(t, "raised", p, s)
            elif any(old.get(k) != s.get(k) for k in WATCH):
                self._write(t, "updated", p, s)
        for p in set(self.prev) - set(cur):
            self._write(t, "cleared", p, dict(self.prev[p], active=False))
        self.prev = {p: dict(s) for p, s in cur.items()}

    def flush(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(self.lines)
        self.lines = []


def flush_cycles(mon, day, cyc_dir):
    rt = mon._rt
    cyc = pd.DataFrame(list(rt.cycles))
    rt.cycles.clear()
    notes = [dict(a) for a in rt.notified]
    rt.notified.clear()
    if not cyc.empty:
        if "zn" in cyc:
            zn = pd.json_normalize(cyc.pop("zn").apply(lambda d: d if isinstance(d, dict) else {}))
            cyc = pd.concat([cyc.reset_index(drop=True), zn.add_prefix("zn_")], axis=1)
        cyc.to_csv(cyc_dir / f"{day:%Y-%m-%d}.csv.gz", index=False, encoding="utf-8-sig", float_format="%.6g")
    return cyc, notes


# --------------------------------------------------------------------------- #
# 한 프로세스 = 펌프 묶음 하나, 전 기간
# --------------------------------------------------------------------------- #
def run_group(pumps, files, part_dir, max_rows=None, resume=True):
    """하루가 끝날 때마다 상태(state.pkl)를 저장한다. 다시 실행하면 마지막으로 끝난 날 다음부터 이어 돈다
    (저장한 상태를 그대로 불러오므로 끊김 없이 돌린 것과 결과가 같다)."""
    import torch
    torch.set_num_threads(1)                                   # 작은 모델 — 스레드 경합만 늘어난다 (값은 같다)
    part_dir = Path(part_dir)
    (part_dir / "cycles").mkdir(parents=True, exist_ok=True)
    (part_dir / "events").mkdir(parents=True, exist_ok=True)
    state_f = part_dir / "state.pkl"
    tags = needed_tags(pumps)
    done, t_all = None, time.time()
    if resume and state_f.exists():
        with open(state_f, "rb") as f:
            st = pickle.load(f)
        mon, ev, notes_all, done = st["mon"], st["ev"], st["notes"], st["done"]
    else:
        mon, ev, notes_all = make_monitor(pumps), EventLog(), []
    log = open(part_dir / "run_log.txt", "a" if done else "w", encoding="utf-8")
    if done:
        log.write(f"--- {done} 까지 저장된 상태에서 이어 돈다 ---\n")
    todo = [p for p in files if done is None or p.stem > done]
    for i, p in enumerate(todo, 1):
        t0 = time.time()
        df = pd.read_csv(p, encoding="utf-8-sig", nrows=max_rows, usecols=lambda c: c == "Time" or c in tags)
        times = pd.to_datetime(df.pop("Time"), format="ISO8601")
        cols = list(df.columns)
        vals = df.to_numpy(float)
        ok_rows = ~np.isnan(vals).any(axis=1)
        for t, v, ok in zip(times, vals.tolist(), ok_rows):
            row = dict(zip(cols, v)) if ok else {c: x for c, x in zip(cols, v) if x == x}
            mon._faults.clock = t
            ev.update(t, mon.check(row, now=t), mon._rt.diag.state)
        cyc, notes = flush_cycles(mon, pd.Timestamp(p.stem), part_dir / "cycles")
        notes_all += notes
        ev.flush(part_dir / "events" / f"{p.stem}.jsonl")
        tmp = state_f.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump({"mon": mon, "ev": ev, "notes": notes_all, "done": p.stem}, f)
        tmp.replace(state_f)                                   # 상태 저장 = 그 날 결과 확정
        el = time.time() - t_all
        k = len(files) - len(todo) + i
        log.write(f"[{'·'.join(pumps)} {k}/{len(files)}] {p.stem} 틱 {len(vals):,} 사이클 {len(cyc):,} "
                  f"이벤트 {ev.n} 첫 알림 {len(notes)} | {time.time() - t0:.0f}s (경과 {el / 60:.1f}분, "
                  f"남은 {el / i * (len(todo) - i) / 60:.1f}분)\n")
        log.flush()
    log.close()
    pd.DataFrame(notes_all).to_csv(part_dir / "notifications.csv", index=False, encoding="utf-8-sig")
    return pumps, ev.n, time.time() - t_all


# --------------------------------------------------------------------------- #
# 합치기
# --------------------------------------------------------------------------- #
FEATURES_8 = ["pump_resid", "r_phys", "t_self", "decel_half_sec", "release_half_sec", "ft_cv", "pt_std", "P0"]
FEATURE_KO = {"pump_resid": "펌프 잔차", "r_phys": "압력/기대", "t_self": "응답 시간", "decel_half_sec": "감속 반감",
              "release_half_sec": "압력 해제 반감", "ft_cv": "유량 흔들림", "pt_std": "압력 흔들림", "P0": "시작 전 압력"}


def feature_cols(z, tag):
    """창 피처 편차 중앙값 z(±1 = 정상 한계) → 주 피처·방향, 0.5 넘은 피처 목록, 피처별 값 열."""
    z = {f: v for f, v in (z or {}).items() if v is not None}
    out = {f"feature_{tag}": None, f"feature_{tag}_ko": None, f"features_{tag}_over05": None}
    if z:
        f = max(z, key=lambda k: abs(z[k]))
        d = "높음" if z[f] > 0 else "낮음"
        out[f"feature_{tag}"] = f"{f} {d}"
        out[f"feature_{tag}_ko"] = f"{FEATURE_KO.get(f, f)} {d} ({z[f]:+.2f})"
        big = sorted((k for k in z if abs(z[k]) >= 0.5), key=lambda k: -abs(z[k]))
        out[f"features_{tag}_over05"] = ";".join(f"{k}{z[k]:+.2f}" for k in big)
    out.update({f"zn_{f}": z.get(f) for f in FEATURES_8})
    return out


def episodes(events):
    rows, open_ = [], {}
    for e in events:
        k = e["key"]
        if e["event"] == "raised":
            open_[k] = {"pump": k, "raised_kst": e["ts_kst"], "reason_first": e["reason"],
                        "message_first": e["message"], "type": e["type"], "device": e["device"],
                        "reasons": [e["reason"]], "max_level": e.get("level"),
                        "top_first": ";".join(x["feature"] for x in e.get("top") or []), "n_updates": 0,
                        "last_detected_kst": None, "cleared_kst": None,
                        **feature_cols(e.get("zn_med"), "first"),
                        "evidence_first": round(float((e.get("evidence") or {}).get(e.get("diag_code"), np.nan)), 3)
                        if e.get("diag_code") in (e.get("evidence") or {}) else None,
                        "_peak": (0.0, None)}
        ep = open_.get(k)
        if ep is None:
            continue
        for f, v in (e.get("zn_med") or {}).items():           # 경고 동안 가장 크게 벗어난 피처
            if v is not None and abs(v) > ep["_peak"][0]:
                ep["_peak"] = (abs(v), f"{f} {'높음' if v > 0 else '낮음'} ({v:+.2f})")
        if e["reason"] not in ep["reasons"]:
            ep["reasons"].append(e["reason"])
        if LEVEL_RANK.get(e.get("level"), -1) > LEVEL_RANK.get(ep["max_level"], -1):
            ep["max_level"] = e["level"]
        ep["last_detected_kst"] = (pd.Timestamp(e["last_detected"]).tz_convert("Asia/Seoul")
                                   .tz_localize(None).strftime("%Y-%m-%d %H:%M:%S"))
        if e["event"] == "updated":
            ep["n_updates"] += 1
        if e["event"] == "cleared":
            ep["cleared_kst"] = e["ts_kst"]
            rows.append(open_.pop(k))
    rows += list(open_.values())                               # 재생 끝까지 안 내려간 경고 (cleared 빈칸)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["reasons"] = df.reasons.str.join(";")
    df["peak_feature"] = df.pop("_peak").map(lambda x: x[1])
    df["duration_h"] = ((pd.to_datetime(df.cleared_kst) - pd.to_datetime(df.raised_kst))
                        .dt.total_seconds() / 3600).round(2)
    df = df.sort_values(["raised_kst", "pump"]).reset_index(drop=True)
    df.insert(0, "episode_id", [f"R{i + 1:04d}" for i in range(len(df))])
    return df


def merge(part_dirs, files, out_dir):
    out_dir = Path(out_dir)
    (out_dir / "cycles").mkdir(parents=True, exist_ok=True)
    events = []
    for d in part_dirs:
        for p in files:
            ef = Path(d) / "events" / f"{p.stem}.jsonl"
            if ef.exists():
                with open(ef, encoding="utf-8") as f:
                    events += [json.loads(l) for l in f if l.strip()]
    events.sort(key=lambda e: (e["ts_kst"], e["key"]))
    with open(out_dir / "warnings.jsonl", "w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    ep = episodes(events)
    ep.to_csv(out_dir / "warning_episodes.csv", index=False, encoding="utf-8-sig")

    nts = [pd.read_csv(Path(d) / "notifications.csv", encoding="utf-8-sig") for d in part_dirs
           if (Path(d) / "notifications.csv").stat().st_size > 5]
    nt = pd.concat(nts).sort_values(["time", "pump"]) if nts else pd.DataFrame()
    if not nt.empty:
        nt = nt[[c for c in ["time", "pump", "pumps", "reason", "type", "part", "head", "label", "message",
                             "evidence", "relay", "relay_fallback", "priority"] if c in nt.columns]]
    nt.to_csv(out_dir / "notifications.csv", index=False, encoding="utf-8-sig")

    modes = []
    for p in files:
        parts = [Path(d) / "cycles" / f"{p.stem}.csv.gz" for d in part_dirs]
        parts = [pd.read_csv(x, encoding="utf-8-sig", low_memory=False) for x in parts if x.exists()]
        if not parts:
            continue
        c = pd.concat(parts).sort_values(["t_judge", "pump"])
        c.to_csv(out_dir / "cycles" / f"{p.stem}.csv.gz", index=False, encoding="utf-8-sig")
        modes.append(c.groupby(["pump", "mode"]).size())
    mc = (pd.concat(modes, axis=1).fillna(0).sum(axis=1).astype(int).unstack(fill_value=0)
          if modes else pd.DataFrame())
    mc.to_csv(out_dir / "cycle_modes_by_pump.csv", encoding="utf-8-sig")
    n_ev = {k: sum(e["event"] == k for e in events) for k in ("raised", "updated", "cleared")}
    return n_ev, ep, nt, mc


def md_table(df):
    """DataFrame → 마크다운 표 (tabulate 없이)."""
    d = df.reset_index()
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "---|" * len(d.columns)
    body = ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def write_summary(out_dir, files, n_ev, ep, nt, mc, sec, serial):
    L = ["# 펌프 모델 재생 결과", "",
         f"- 기간: {files[0].stem} ~ {files[-1].stem} ({len(files)}일), 입력 `data/pump_raw/`",
         "- 모델: `model_review_1103/backend` (PumpMonitor.check 그대로), 근무표 `model_review_1103/shared/operation.json`",
         f"- 실행: {'14대 한 프로세스 (운영과 같음)' if serial else '헤드 짝 7개 병렬 — 공통 원인 문구 꼬리만 빠짐'}, "
         f"{sec / 60:.1f}분",
         f"- 경고 이벤트: {n_ev}",
         f"- 경고 건수(raised~cleared): {len(ep)}, 그중 재생 끝까지 안 내려감: "
         f"{int(ep.cleared_kst.isna().sum()) if not ep.empty else 0}",
         f"- 사람에게 간 첫 알림(notifications): {len(nt)}", ""]
    if not ep.empty:
        L += ["## 펌프별 경고 건수 (첫 사유별)", "",
              md_table(ep.pivot_table(index="pump", columns="reason_first", values="episode_id",
                                      aggfunc="count", fill_value=0)), ""]
    if not mc.empty:
        L += ["## 펌프별 사이클 판정 모드", "", "자동 운전만 경고 판정으로 이어진다.", "", md_table(mc), ""]
    (Path(out_dir) / "summary.md").write_text("\n".join(L), encoding="utf-8")


def main(start, end, out_dir, serial=False, max_rows=None, workers=7, fresh=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(RAW_DIR.glob("2026-*.csv"))
             if pd.Timestamp(start) <= pd.Timestamp(p.stem) < pd.Timestamp(end)]
    groups = [ALL_PUMPS] if serial else GROUPS
    part_dirs = [out_dir / "parts" / "_".join(g) for g in groups]
    # 작업 프로세스의 문자열 해시 고정 — 운영 WindowTracker 의 창 이유 최빈값(max(set(rs), key=rs.count))이
    # 동률일 때 set 순서로 갈리는데, 그 순서가 실행마다 바뀐다. 고정해야 이어 돌리기·다시 돌리기 결과가 같다.
    # (경고 여부·사유에는 영향 없음 — 사이클 기록의 window_reason 문구만)
    import os
    os.environ["PYTHONHASHSEED"] = "0"
    if fresh:
        import shutil
        shutil.rmtree(out_dir / "parts", ignore_errors=True)
    log = open(out_dir / "run_log.txt", "a", encoding="utf-8")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    t_all = time.time()
    say(f"재생 {files[0].stem} ~ {files[-1].stem} ({len(files)}일) · 묶음 {len(groups)}개 · "
        f"backend = {REVIEW / 'backend'} · 진행 상황은 parts/*/run_log.txt")
    if len(groups) == 1:
        run_group(groups[0], files, part_dirs[0], max_rows, not fresh)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(groups))) as pool:
            futs = [pool.submit(run_group, g, files, d, max_rows, not fresh) for g, d in zip(groups, part_dirs)]
            for fu in as_completed(futs):
                pumps, n, sec = fu.result()
                say(f"  {'·'.join(pumps)} 끝 — 이벤트 {n}, {sec / 60:.1f}분")
    n_ev, ep, nt, mc = merge(part_dirs, files, out_dir)
    sec = time.time() - t_all
    write_summary(out_dir, files, n_ev, ep, nt, mc, sec, len(groups) == 1)
    say(f"완료 — {sec / 60:.1f}분. 경고 {len(ep)}건, 첫 알림 {len(nt)}건 → {out_dir}")
    log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2026-09-14")
    ap.add_argument("--end", default="2026-11-20")
    ap.add_argument("--out", default=str(HERE / "data" / "replay"))
    ap.add_argument("--serial", action="store_true", help="14대 한 프로세스 (운영과 완전히 같음, 느림)")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--fresh", action="store_true", help="저장된 상태를 지우고 처음부터")
    ap.add_argument("--max-rows", type=int, default=None, help="하루당 앞쪽 행만 (속도 확인용)")
    a = ap.parse_args()
    main(a.start, a.end, a.out, a.serial, a.max_rows, a.workers, a.fresh)
