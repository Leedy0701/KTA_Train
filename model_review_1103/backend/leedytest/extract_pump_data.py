"""운영 펌프 모델 입력 90태그를 일별 CSV 로 만든다 → leedytest/data/pump_raw/YYYY-MM-DD.csv

    python model_review_1103/backend/leedytest/extract_pump_data.py
    python model_review_1103/backend/leedytest/extract_pump_data.py --start "2026-09-14 07:00" --end "2026-11-20 00:00"

태그 90개 (pump_settings.json 기준, backend 코드는 읽기만 한다)
- 펌프 고유 70: Pump_BuildUp_ / g_s_SV_ / Hz_Out_ / Scale_Out___FT_ / Scale_Out___PT_ × 14대
- 탱크 온도 8 : TK_Temp_PV_{P1~P5, I1~I3}  (백엔드 별칭 — 모델은 Scale_Out___TT_ 대신 받는다)
- 사출 7      : Shot_Injection_{HD1_P1 … HD4_P1}
- 알람 4      : AL_Line_Bit, AL_MA_Bit, AL_Tank_Bit, AL_ETC_Bit
- 가동 1      : Auto_Running_PL  (백엔드 별칭 — 모델은 Auto_Running 대신 받는다)

기존 추출을 먼저 쓰고, 빈 곳만 현장 DB 에서 받아 같은 캐시에 보탠다.
- 펌프·탱크 78태그: model_review_1103/cache/raw/pump/*.csv          (빈 곳 → pump_check/extract_raw_csv.main)
- 보조 12태그     : model_review_1103/cache/raw/pump_replay_aux/*.pkl.xz (빈 곳 → review_lib.db.fetch_day)
보조 태그는 값이 바뀔 때 + 5분 스냅샷에만 기록되고, 그 시각은 펌프 0.5초 틱 시각의 부분집합이다
(10-07 확인: 100%). 그래서 틱 시각에 앞 값으로 채워 붙이면 행이 늘지 않는다 (review_lib.pump_csv.replay_input 과 같은 방식).

값은 PLC 원시값 그대로 (단위 변환 없음). Time = naive KST. 이미 만든 날은 건너뛴다 (--force 로 다시).
"""
import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent                     # backend/leedytest
BACKEND = HERE.parent                                      # model_review_1103/backend (읽기 전용)
REVIEW = BACKEND.parent                                    # model_review_1103
OUT_DIR = HERE / "data" / "pump_raw"
MAIN_DIR = REVIEW / "cache" / "raw" / "pump"
sys.path.insert(0, str(REVIEW))
sys.path.insert(0, str(REVIEW / "pump_check"))

from review_lib import db                                   # noqa: E402
from review_lib.pump_csv import REPLAY_AUX                  # noqa: E402  (보조 12태그 — 캐시 group 과 짝)

AUX_GROUP = "pump_replay_aux"


def tag_lists():
    s = json.load(open(BACKEND / "models" / "pump_cycle" / "pump_settings.json", encoding="utf-8"))
    pumps = list(s["pumps"])
    own = [f"{pre}{p}" for p in pumps
           for pre in ("Pump_BuildUp_", "g_s_SV_", "Hz_Out_", "Scale_Out___FT_", "Scale_Out___PT_")]
    tanks = sorted({v["tank"] for v in s["pumps"].values()}, key=lambda t: (t[0] != "P", t))
    main = own + [f"TK_Temp_PV_{t}" for t in tanks]
    return main, list(REPLAY_AUX)


def main_files(day):
    """그 날의 펌프 CSV (하루 파일 또는 부분 파일 여러 개)."""
    return sorted(MAIN_DIR.glob(f"{day:%Y-%m-%d}*.csv"))


def main_covered_until(day):
    """그 날 펌프 CSV 가 덮는 끝 시각 (파일 이름 기준)."""
    end = None
    for p in main_files(day):
        stem = p.stem
        if len(stem) == 10:
            return day + pd.Timedelta(days=1)
        e = stem.split("-")[-1]                                 # 2026-11-13_0000-1100 → 1100
        t = day + pd.Timedelta(hours=int(e[:2]), minutes=int(e[2:]))
        if e == "0000":
            t = day + pd.Timedelta(days=1)
        end = t if end is None else max(end, t)
    return end


def fill_main(start, end, sleep_sec):
    """펌프 CSV 캐시의 빈 곳을 기존 추출기(extract_raw_csv, 124태그 같은 형식)로 받는다."""
    holes = []
    for day in pd.date_range(start.normalize(), (end - pd.Timedelta(seconds=1)).normalize(), freq="D"):
        cov = main_covered_until(day)
        s = max(start, day if cov is None else cov)
        e = min(end, day + pd.Timedelta(days=1))
        if s < e:
            holes.append((s, e))
    if not holes:
        print("펌프 CSV 캐시: 빈 곳 없음")
        return
    print(f"펌프 CSV 캐시 빈 곳 {len(holes)}개 → DB 에서 받음: {holes[0][0]} ~ {holes[-1][1]}")
    import extract_raw_csv
    s, e = holes[0][0], holes[-1][1]
    extract_raw_csv.main(s, e, sleep_sec)                      # 이미 있는 구간 파일은 건너뛴다


def fill_aux(days, sleep_sec):
    todo = [d for d in days if not (REVIEW / "cache" / "raw" / AUX_GROUP / f"{d:%Y-%m-%d}.pkl.xz").exists()]
    print(f"보조 태그 캐시: {len(days)}일 중 받을 것 {len(todo)}일")
    for i, d in enumerate(todo, 1):
        t0 = time.time()
        for wait in (0, 30, 60, 120):
            if wait:
                print(f"   재시도 {wait}초 대기", flush=True)
                time.sleep(wait)
            try:
                df = db.fetch_day(d, REPLAY_AUX, group=AUX_GROUP)
                status = f"ok {len(df):,}행"
                break
            except Exception as ex:                             # noqa: BLE001
                status = f"FAIL {type(ex).__name__}: {ex}"[:200]
        print(f"[{i}/{len(todo)}] aux {d:%m-%d} {status} {time.time() - t0:.1f}s", flush=True)
        time.sleep(sleep_sec)


def load_aux(days, aux_tags):
    parts = []
    for d in days:
        f = REVIEW / "cache" / "raw" / AUX_GROUP / f"{d:%Y-%m-%d}.pkl.xz"
        if f.exists():
            parts.append(pd.read_pickle(f))
    a = pd.concat(parts).sort_index()
    a = a[~a.index.duplicated(keep="last")]
    return a[[c for c in aux_tags if c in a.columns]]


def build_day(day, start, end, main_tags, aux, aux_tags):
    s, e = max(start, day), min(end, day + pd.Timedelta(days=1))
    parts = []
    for p in main_files(day):
        df = pd.read_csv(p, usecols=lambda c: c == "Time" or c in main_tags, encoding="utf-8-sig")
        df["Time"] = pd.to_datetime(df["Time"], format="ISO8601")
        parts.append(df.set_index("Time"))
    if not parts:
        return None, "펌프 CSV 없음"
    m = pd.concat(parts).sort_index()
    m = m[~m.index.duplicated(keep="last")]
    m = m[(m.index >= s) & (m.index < e)]
    if m.empty:
        return None, "구간 안에 행 없음"
    # 보조 태그: 틱 시각 ∪ 구간 안 보조 기록 시각에 앞 값으로 채운다 (구간 앞 값도 이어받음)
    idx = m.index.union(aux.index[(aux.index >= s) & (aux.index < e)])
    a = aux.reindex(aux.index.union(idx)).ffill().reindex(idx)
    out = m.reindex(idx).ffill().join(a)
    out.index.name = "Time"
    cols = main_tags + aux_tags
    miss = [c for c in cols if c not in out.columns or out[c].isna().all()]
    return out.reindex(columns=cols), (f"빈 태그 {miss}" if miss else "")


def check_tags(cols):
    """운영 펌프 모델이 이 열로 필요한 태그를 다 받는지 (별칭 포함) — backend 코드로 확인."""
    from review_lib import backend
    backend.use("v2.1")
    with contextlib.redirect_stdout(io.StringIO()):
        from tools_yeji.pump_models.pump_realtime import PumpRealtimeGroup
        miss = PumpRealtimeGroup().missing_tags(cols)
    print("운영 모델 기준 빠진 태그:", miss or "없음")


def main(start, end, sleep_sec, force):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    main_tags, aux_tags = tag_lists()
    print(f"태그 {len(main_tags) + len(aux_tags)}개 (펌프·탱크 {len(main_tags)}, 보조 {len(aux_tags)}) "
          f"/ 구간 {start} ~ {end}")
    days = list(pd.date_range(start.normalize(), (end - pd.Timedelta(seconds=1)).normalize(), freq="D"))

    fill_main(start, end, sleep_sec)
    fill_aux(days, sleep_sec)
    aux = load_aux(days, aux_tags)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for i, day in enumerate(days, 1):
        p = OUT_DIR / f"{day:%Y-%m-%d}.csv"
        if p.exists() and not force:
            print(f"[{i}/{len(days)}] {day:%m-%d} 있음 — 건너뜀")
            continue
        t0 = time.time()
        df, note = build_day(day, start, end, main_tags, aux, aux_tags)
        if df is None:
            print(f"[{i}/{len(days)}] {day:%m-%d} 건너뜀 — {note}", flush=True)
            continue
        df.to_csv(p.with_suffix(".tmp"), float_format="%.10g", encoding="utf-8-sig")
        p.with_suffix(".tmp").replace(p)
        print(f"[{i}/{len(days)}] {day:%m-%d} {len(df):>8,}행 {df.index[0]:%H:%M:%S}~{df.index[-1]:%H:%M:%S} "
              f"{time.time() - t0:5.1f}s (경과 {(time.time() - t_all) / 60:.1f}분) {note}", flush=True)

    check_tags(main_tags + aux_tags)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2026-09-14 07:00")
    ap.add_argument("--end", default="2026-11-20 00:00")
    ap.add_argument("--sleep", type=float, default=5.0, help="DB 요청 사이 휴식(초) — 현장 DB 보호")
    ap.add_argument("--force", action="store_true", help="이미 만든 날도 다시 만든다")
    a = ap.parse_args()
    main(a.start, a.end, a.sleep, a.force)
