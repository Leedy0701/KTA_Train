"""운영 기준선 학습 구간의 앞부분(09-10 00:00 ~ 09-14 07:00) 사이클 — 재생 입력 data/pump_raw 가 09-14 07:00 부터라 빠진 날.

    python model_review_1103/backend/leedytest/pressure/build_early.py

- 입력: 캐시만 쓴다 (DB 조회 없음). 펌프·탱크 = cache/raw/pump/*.csv, 보조 12태그 = cache/raw/pump_replay_aux/*.pkl.xz
  extract_pump_data.build_day 그대로 → data/pump_raw_early/YYYY-MM-DD.csv (기존 data/pump_raw 는 건드리지 않음)
- 사이클: build_cycles.run_day 그대로 (운영 전처리) → data/pressure/cycles_early.pkl
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
LEEDY = HERE.parent
sys.path.insert(0, str(LEEDY))
sys.path.insert(0, str(HERE))
import extract_pump_data as epd  # noqa: E402

OUT_RAW = LEEDY / "data" / "pump_raw_early"
START, END = pd.Timestamp("2026-09-10 00:00"), pd.Timestamp("2026-09-14 07:00")


def build_inputs():
    OUT_RAW.mkdir(parents=True, exist_ok=True)
    main_tags, aux_tags = epd.tag_lists()
    days = list(pd.date_range(START.normalize(), (END - pd.Timedelta(seconds=1)).normalize(), freq="D"))
    aux = epd.load_aux(days, aux_tags)
    files = []
    for day in days:
        df, note = epd.build_day(day, START, END, main_tags, aux, aux_tags)
        if df is None:
            print(f"{day:%m-%d} 건너뜀 — {note}")
            continue
        p = OUT_RAW / f"{day:%Y-%m-%d}.csv"
        df.to_csv(p, float_format="%.10g", encoding="utf-8-sig")
        files.append(p)
        print(f"{day:%m-%d} {len(df):,}행 {df.index[0]:%H:%M:%S}~{df.index[-1]:%H:%M:%S} {note}")
    return files


if __name__ == "__main__":
    t0 = time.time()
    files = build_inputs()
    import build_cycles as bc                                          # backend.use("v2.1") + 운영 import
    with ProcessPoolExecutor(len(files)) as ex:
        res = list(ex.map(bc.run_day, files))
    c = pd.DataFrame([r for day in res for r in day])
    c.to_pickle(LEEDY / "data" / "pressure" / "cycles_early.pkl")
    print(f"{len(files)}일, {len(c):,} 사이클, {(time.time() - t0) / 60:.1f}분")
    print(c.groupby("pump").size().to_dict())
