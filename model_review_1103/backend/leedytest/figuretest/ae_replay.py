"""펌프 한 대의 사이클을 운영 펌프 코드(PumpRealtimeGroup)로 다시 만들고, AE 에 들어간 입력을 사이클마다 통째로 남긴다.

    python model_review_1103/backend/leedytest/figuretest/ae_replay.py --pump P1 [--start 2026-09-14 --end 2026-11-20]

- 입력: leedytest/data/pump_raw/YYYY-MM-DD.csv (run_pump_replay 와 같은 입력, 행 하나 = 틱 하나)
- 운영 코드 그대로: 전처리(PumpProcessor) → 채점(CycleScorer.score_one) → 창 판정(WindowTracker) → 진단.
  _on_cycle 만 감싸서, 원래 메서드를 부른 뒤 사이클 dict(AE 조건 dHz_prev 포함)와 판정 기록을 함께 저장한다.
- PumpMonitor 의 근무 단위 유지(hold)·경고 이벤트·경보 목록(diag.alerts)은 돌리지 않는다 (사이클 판정과 창 등급은 같다).
- 출력: leedytest/data/<펌프 소문자>_ae/cycles.pkl  (ae_present.py 가 읽는다)
"""
import argparse
import contextlib
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LEEDY = HERE.parent
sys.path.insert(0, str(LEEDY))
import run_pump_replay as rpr  # noqa: E402  (backend.use("v2.1") 와 운영 import 를 여기서 한다)

with contextlib.redirect_stdout(io.StringIO()):
    from tools_yeji.pump_models.pump_realtime import PumpRealtimeGroup  # noqa: E402


def out_dir(pump):
    return LEEDY / "data" / f"{pump.lower()}_ae"


class Capture:
    def __init__(self, grp):
        self.grp, self.rows = grp, []

    def __call__(self, p, cy, t):
        type(self.grp)._on_cycle(self.grp, p, cy, t)            # 운영 코드
        rec = self.grp.last[p]
        self.rows.append({**{k: v for k, v in cy.items()}, "mode": rec["mode"], "level": rec["level"],
                          "score_rt": rec["score"], "zmax_rt": rec["zmax"], "reason": rec["reason"],
                          "pump_level": rec["pump_level"], "notify": rec["notify"], "window_reason": rec.get("window_reason"),
                          "group_rt": rec.get("group"), "t_judge": t})


def run_files(files, pump):
    """파일 묶음 하나를 한 프로세스에서 이어 돈다. 반환: 사이클 행 목록."""
    with contextlib.redirect_stdout(io.StringIO()):
        grp = PumpRealtimeGroup(pumps=[pump])
    cap = Capture(grp)
    grp._on_cycle = cap
    # 경보 목록(diag.alerts)은 이 조사에 안 쓴다. 작업 트리 pump_diagnose.py 에서 RULES 의 "flowmeter_low" 가 빠져
    # evidence() 가 그 코드를 고르면 KeyError 가 난다 (P1 09-27 에서 확인). 사이클 점수·창 등급·진단 상태(diag.update)는 그대로다.
    grp.diag.alerts = lambda t: []
    tags = rpr.needed_tags([pump])
    for p in files:
        df = pd.read_csv(p, encoding="utf-8-sig", usecols=lambda c: c == "Time" or c in tags)
        times = pd.to_datetime(df.pop("Time"), format="ISO8601")
        cols, vals = list(df.columns), df.to_numpy(float)
        ok_rows = ~np.isnan(vals).any(axis=1)
        for t, v, ok in zip(times, vals.tolist(), ok_rows):
            row = dict(zip(cols, v)) if ok else {c: x for c, x in zip(cols, v) if x == x}
            grp.update(t, row)
    return cap.rows


def main(pumps, start, end, jobs):
    """(펌프, 하루) = 작업 하나 (병렬). 밤마다 30분 넘게 사이클이 없어 창이 비워지므로 이어 돈 것과 사이클 점수가 같다
    (하루 첫 사이클의 dHz_prev·창 첫 10사이클 정도만 다를 수 있다)."""
    from concurrent.futures import ProcessPoolExecutor
    files = [p for p in sorted(rpr.RAW_DIR.glob("2026-*.csv")) if pd.Timestamp(start) <= pd.Timestamp(p.stem) < pd.Timestamp(end)]
    tasks = [(pump, p) for pump in pumps for p in files]
    t_all = time.time()
    with ProcessPoolExecutor(jobs) as ex:
        res = list(ex.map(run_files, [[p] for _, p in tasks], [pump for pump, _ in tasks]))
    for pump in pumps:
        rows = [r for (pp, _), day in zip(tasks, res) if pp == pump for r in day]
        out = out_dir(pump)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_pickle(out / "cycles.pkl")
        print(f"{pump} 끝 {len(files)}일, {len(rows):,} 사이클 → {out / 'cycles.pkl'}")
    print(f"전체 {(time.time() - t_all) / 60:.1f}분")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pump", required=True, help="예: P1 또는 P3,P4,I1 (쉼표로 여러 대)")
    ap.add_argument("--start", default="2026-09-14")
    ap.add_argument("--end", default="2026-11-20")
    ap.add_argument("--jobs", type=int, default=14)
    a = ap.parse_args()
    main(a.pump.split(","), a.start, a.end, a.jobs)
