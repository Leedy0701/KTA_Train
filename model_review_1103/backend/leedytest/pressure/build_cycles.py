"""14대 사이클 피처 — 운영 전처리(PumpRealtimeGroup → PumpProcessor) 그대로, 채점은 하지 않는다.

    python model_review_1103/backend/leedytest/pressure/build_cycles.py

입력 leedytest/data/pump_raw/YYYY-MM-DD.csv, 하루 = 프로세스 하나 (밤 정지로 상태가 이어지지 않아 결과가 같다).
출력 leedytest/data/pressure/cycles.pkl — 사이클 dict 전부 (PT, FT, Hz, mu_rel, steady_src, n_hz_levels, P0, flag_* …).
"""
import contextlib
import io
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LEEDY = HERE.parent
sys.path.insert(0, str(LEEDY))
import run_pump_replay as rpr  # noqa: E402  (backend.use("v2.1") + 운영 import)

with contextlib.redirect_stdout(io.StringIO()):
    from tools_yeji.pump_models.pump_realtime import PumpRealtimeGroup  # noqa: E402

OUT = LEEDY / "data" / "pressure"


def run_day(path):
    with contextlib.redirect_stdout(io.StringIO()):
        grp = PumpRealtimeGroup(pumps=rpr.ALL_PUMPS)
    rows = []
    grp._on_cycle = lambda p, cy, t: rows.append({**cy, "pump": p})   # 채점·창 판정 없이 사이클만
    grp.diag.alerts = lambda t: []
    tags = rpr.needed_tags(rpr.ALL_PUMPS)
    df = pd.read_csv(path, encoding="utf-8-sig", usecols=lambda c: c == "Time" or c in tags)
    times = pd.to_datetime(df.pop("Time"), format="ISO8601")
    cols, vals = list(df.columns), df.to_numpy(float)
    ok_rows = ~np.isnan(vals).any(axis=1)
    for t, v, ok in zip(times, vals.tolist(), ok_rows):
        grp.update(t, dict(zip(cols, v)) if ok else {c: x for c, x in zip(cols, v) if x == x})
    return rows


if __name__ == "__main__":
    t0 = time.time()
    files = sorted(rpr.RAW_DIR.glob("2026-*.csv"))
    with ProcessPoolExecutor(14) as ex:
        res = list(ex.map(run_day, files))
    c = pd.DataFrame([r for day in res for r in day])
    OUT.mkdir(parents=True, exist_ok=True)
    c.to_pickle(OUT / "cycles.pkl")
    print(f"{len(files)}일, {len(c):,} 사이클, {(time.time() - t0) / 60:.1f}분 → {OUT / 'cycles.pkl'}")
    print(c.groupby("pump").size().to_dict())
