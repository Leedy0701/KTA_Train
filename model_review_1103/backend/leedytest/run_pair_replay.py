"""펌프 짝 하나를 정한 기간만 이어 돌린다 (사건 조사용).

    python model_review_1103/backend/leedytest/run_pair_replay.py --pair P5,I5 --start 2026-11-01 --end 2026-11-18

run_pump_replay.run_group 그대로 (운영 PumpMonitor, 날짜를 끊지 않고 이어 돈다 — 근무 유지·운영일 첫 알림까지 운영과 같다).
입력 data/pump_raw/, 출력 data/replay_<짝>_<시작MMDD>/ (run_pump_replay 와 같은 형식). backend 코드는 읽기만 한다.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_pump_replay as rpr  # noqa: E402


def main(pair, start, end):
    files = [p for p in sorted(rpr.RAW_DIR.glob("2026-*.csv"))
             if pd.Timestamp(start) <= pd.Timestamp(p.stem) < pd.Timestamp(end)]
    out = HERE / "data" / f"replay_{'_'.join(pair)}_{pd.Timestamp(start):%m%d}"
    part = out / "parts" / "_".join(pair)
    rpr.run_group(pair, files, part)                          # 하루마다 상태 저장 — 끊겨도 다시 실행하면 이어 돈다
    rpr.merge([part], files, out)
    print(f"끝 → {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", required=True, help="예: P5,I5")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True, help="끝 날짜 (그날은 미포함)")
    a = ap.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":                # 해시 고정은 프로세스 시작 전에만 먹는다
        sys.exit(subprocess.run([sys.executable, __file__, *sys.argv[1:]],
                                env={**os.environ, "PYTHONHASHSEED": "0"}).returncode)
    main(a.pair.split(","), a.start, a.end)
