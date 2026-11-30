"""09-10 ~ 11-26 14대 사이클 — 운영 전처리(PumpRealtimeGroup → PumpProcessor) 그대로.

    python model_review_1103/backend/leedytest/baseline_form/build_cycles_all.py

입력 (하루 = 프로세스 하나, pressure/build_cycles.run_day 그대로)
- 09-10 ~ 09-14 : data/pump_raw_pre/   (하루 통째. 09-14 도 00:00 부터)
- 09-15 ~ 11-19 : data/pressure/cycles.pkl 를 그대로 다시 쓴다 (같은 run_day 로 만든 것)
- 11-20 ~ 11-26 : data/pump_raw_post/  (extract_extra.py)
출력 data/baseline_form/cycles_all.pkl
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
LEEDY = HERE.parent
sys.path.insert(0, str(LEEDY / "pressure"))
from build_cycles import run_day  # noqa: E402

DATA = LEEDY / "data"
OUT = DATA / "baseline_form"

if __name__ == "__main__":
    t0 = time.time()
    files = sorted((DATA / "pump_raw_pre").glob("2026-*.csv")) + sorted((DATA / "pump_raw_post").glob("2026-*.csv"))
    with ProcessPoolExecutor(min(14, len(files))) as ex:
        res = list(ex.map(run_day, files))
    new = pd.DataFrame([r for day in res for r in day])
    old = pd.read_pickle(DATA / "pressure" / "cycles.pkl")
    old = old[(pd.to_datetime(old.t_start) >= "2026-09-15") & (pd.to_datetime(old.t_start) < "2026-11-20")]
    c = pd.concat([new, old], ignore_index=True)
    c["t_start"] = pd.to_datetime(c.t_start)
    c = c.sort_values(["pump", "t_start"]).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    c.to_pickle(OUT / "cycles_all.pkl")
    print(f"새로 {len(files)}일 + 기존 09-15~11-19 → {len(c):,} 사이클, {c.t_start.min()} ~ {c.t_start.max()}, "
          f"{(time.time() - t0) / 60:.1f}분")
    print(c.groupby(c.t_start.dt.normalize()).size().to_string())
