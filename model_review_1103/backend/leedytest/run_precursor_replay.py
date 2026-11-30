"""고장 전조 분석용 — 고장 사건이 있는 펌프 짝만, 필요한 날짜만 운영 펌프 모델로 재생한다.

    python model_review_1103/backend/leedytest/run_precursor_replay.py

run_pump_replay.run_group 을 (짝, 하루) 단위로 따로 돌린다. 매일 새 PumpMonitor 로 시작하지만,
야간 정지(30분 넘는 공백)에서 운영 창도 비워지므로 사이클 피처(zn_*, raw_*)·창 등급은 이어 돌린 것과 사실상 같다.
(다른 점: 그날 첫 사이클 앞 상태, 운영일 첫 알림 기억 — 피처 값과 무관)

출력: leedytest/data/replay_precursor/<짝>/<날짜>/cycles/*.csv.gz, events/*.jsonl
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_pump_replay as rpr  # noqa: E402

OUT = HERE / "data" / "replay_precursor"
#: (짝, 시작, 끝 미포함). 사건: P01 P2 10-19 · P02 P7 10-20 · P04 HD4 10-29 · P05 P6 11-14
#: P06 HD4 유압 11-13 · P08 P7 샤프트 파손 09-14 09:56 · 참고(라벨 밖): P7 유량계 고장 09-17 06:58
#: P07(09-13)·P09~P12(HD1-1) 는 기존 재생 replay_hd4_0911 · replay_0914_1015 를 쓴다 (precursor/analyze_all.py)
JOBS = [
    (("P2", "I2"), "2026-09-28", "2026-10-26"),
    (("P7", "I7"), "2026-09-14", "2026-09-19"),
    (("P7", "I7"), "2026-09-28", "2026-11-14"),       # P06 HD4 유압 11-13 까지
    (("P6", "I6"), "2026-10-25", "2026-11-18"),
]


def one(pair, day_file):
    d = OUT / "_".join(pair) / day_file.stem
    if (d / "cycles" / f"{day_file.stem}.csv.gz").exists():
        return pair, day_file.stem, 0.0
    t0 = time.time()
    rpr.run_group(list(pair), [day_file], d, resume=False)
    return pair, day_file.stem, time.time() - t0


def main():
    import os
    os.environ["PYTHONHASHSEED"] = "0"
    files = sorted(rpr.RAW_DIR.glob("2026-*.csv"))
    tasks = [(pair, f) for pair, s, e in JOBS for f in files
             if pd.Timestamp(s) <= pd.Timestamp(f.stem) < pd.Timestamp(e)]
    print(f"작업 {len(tasks)}개", flush=True)
    with ProcessPoolExecutor(max_workers=24) as pool:
        futs = [pool.submit(one, p, f) for p, f in tasks]
        for i, fu in enumerate(as_completed(futs), 1):
            pair, day, sec = fu.result()
            print(f"[{i}/{len(tasks)}] {'·'.join(pair)} {day} {sec:.0f}s", flush=True)


if __name__ == "__main__":
    main()
