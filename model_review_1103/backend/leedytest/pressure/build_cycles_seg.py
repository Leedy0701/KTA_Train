"""대표값 규칙을 '대표 Hz 구간마다 앞 틱 빼기' 로 바꿔 사이클을 다시 만든다 (운영 전처리 그대로, 안정 구간 고르기만 바꿈).

    python model_review_1103/backend/leedytest/pressure/build_cycles_seg.py            # 전체
    python model_review_1103/backend/leedytest/pressure/build_cycles_seg.py --check    # 09-29 I7 사례 2 확인만

운영 cycle_features: 대표 Hz(최빈) 틱 전체에서 처음 STEADY_MIN(5)틱만 뺀다 → 다단 사이클에서 대표 Hz 로 다시 돌아온 직후 틱이 들어간다.
바꾼 규칙(seg): 대표 Hz 틱을 연속 구간으로 나눠, 첫 구간은 앞 5틱, 다시 돌아온 구간은 앞 K틱을 뺀다 (K = 3, 4 둘 다).
  그 뒤는 운영과 같다 — 사출 영향 틱 제외(clean), 3틱 미만이면 사출 중 안정 틱으로 대신(shot), 그래도 3틱 미만이면 값 없음.
  FT · PT · SV 를 같은 틱에서 잡는다: FT_seg{K}, PT_seg{K}, SV_seg{K}, n_seg{K}, src_seg{K}.
운영 값(FT, PT, SV_class …)은 운영 cycle_features 를 그대로 불러 같이 남긴다.
입력: data/pump_raw (09-14 07:00 ~ 11-19), data/pump_raw_early (09-10 ~ 09-14 07:00). 출력: data/pressure/cycles_seg.pkl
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
    import tools_yeji.pump_models.pump_preprocess as pp  # noqa: E402
    from tools_yeji.pump_models.pump_realtime import PumpRealtimeGroup  # noqa: E402

OUT = LEEDY / "data" / "pressure" / "cycles_seg.pkl"
KS = (3, 4)
_ORIG = pp.cycle_features


def _mode(a):
    v, c = np.unique(a, return_counts=True)
    return v[np.argmax(c)]


def seg_values(sv, hz, ft, pt, shot, p, k_re):
    n = len(hz)
    hz_c = _mode(hz)
    idx = np.where(hz == hz_c)[0]
    if len(idx) == 0:
        return None
    run = np.cumsum(np.r_[True, np.diff(idx) > 1])
    stable = np.zeros(n, bool)
    for r in np.unique(run):
        ii = idx[run == r]
        k = p.STEADY_MIN if r == 1 else k_re
        stable[ii[k:]] = True
    clean, src = stable & ~shot, "clean"
    if clean.sum() < p.MIN_CLEAN_TICKS:
        clean, src = stable.copy(), "shot"
    if clean.sum() < p.MIN_CLEAN_TICKS:
        return None
    return float(np.median(ft[clean])), float(np.median(pt[clean])), float(_mode(sv[clean])), int(clean.sum()), src


def cycle_features_seg(t, sv, hz, ft, pt, tt_raw, shot, decay_t, decay_ft, decay_pt, prev_hz, gap_sec, p0, setup):
    f = _ORIG(t, sv, hz, ft, pt, tt_raw, shot, decay_t, decay_ft, decay_pt, prev_hz, gap_sec, p0, setup)
    if f is None:
        return None
    for k in KS:
        v = seg_values(sv, hz, ft, pt, shot, setup.p, k)
        f.update(dict(zip([f"FT_seg{k}", f"PT_seg{k}", f"SV_seg{k}", f"n_seg{k}", f"src_seg{k}"],
                          v if v else [np.nan, np.nan, np.nan, 0, None])))
    return f


def run_day(path):
    pp.cycle_features = cycle_features_seg                       # 이 프로세스 안에서만 바꾼다 (backend 파일은 그대로)
    with contextlib.redirect_stdout(io.StringIO()):
        grp = PumpRealtimeGroup(pumps=rpr.ALL_PUMPS)
    rows = []
    grp._on_cycle = lambda p, cy, t: rows.append({**cy, "pump": p})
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
    if "--check" in sys.argv:
        rows = run_day(LEEDY / "data" / "pump_raw" / "2026-09-29.csv")
        c = pd.DataFrame(rows)
        x = c[(c.pump == "I7") & (pd.to_datetime(c.t_start).dt.strftime("%H:%M:%S") == "11:54:49")]
        print(x[["t_start", "Hz", "SV_class", "FT", "PT", "steady_src", "FT_seg3", "PT_seg3", "SV_seg3", "n_seg3", "src_seg3",
                 "FT_seg4", "PT_seg4", "SV_seg4", "n_seg4"]].to_string(index=False))
        sys.exit()
    t0 = time.time()
    files = sorted((LEEDY / "data" / "pump_raw").glob("2026-*.csv")) + sorted((LEEDY / "data" / "pump_raw_early").glob("2026-*.csv"))
    with ProcessPoolExecutor(14) as ex:
        res = list(ex.map(run_day, files))
    c = pd.DataFrame([r for d in res for r in d]).drop_duplicates(subset=["pump", "t_start"])
    c.to_pickle(OUT)
    print(f"{len(files)}일, {len(c):,} 사이클, {(time.time() - t0) / 60:.1f}분 → {OUT}")
