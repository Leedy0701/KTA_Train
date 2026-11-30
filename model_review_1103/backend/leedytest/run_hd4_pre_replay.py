"""HD4(P7·I7) 재생을 09-11 로 앞당긴다 — P07(09-13 HD4 유압)·P08(09-14 09:56 P7 샤프트 파손) 고장 전 7일 조사용.

    python model_review_1103/backend/leedytest/run_hd4_pre_replay.py

기본 재생(data/pump_raw, replay_0914_1015)은 09-14 07:00 부터라 P08 앞이 3시간뿐이고 P07 앞은 없다.
캐시가 09-11 부터 있으므로 그 앞 이틀(09-11·12, 09-13 은 정지일)을 더 넣어 P7·I7 만 따로 이어 돌린다.

- 입력: 09-11 ~ 09-14 는 data/pump_raw_pre/ 에 하루 통째로 새로 만든다 (extract_pump_data.build_day 와 같은 방식,
  09-14 도 00:00 부터 — 기본 재생은 07:00 부터라 05:32 ~ 07:00 순환·기동이 더 들어간다). 09-15 ~ 09-18 은 data/pump_raw/ 그대로.
- 재생: run_pump_replay.run_group 그대로 (운영 PumpMonitor, 같은 헤드 짝 P7·I7 한 프로세스).
- 출력: data/replay_hd4_0911/ (run_pump_replay 와 같은 형식: warnings.jsonl, warning_episodes.csv, cycles/ …)
backend 코드는 읽기만 한다.
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extract_pump_data as epd   # noqa: E402
import run_pump_replay as rpr      # noqa: E402

PRE_DIR = HERE / "data" / "pump_raw_pre"
OUT = HERE / "data" / "replay_hd4_0911"
PUMPS = ["P7", "I7"]
PRE_DAYS = pd.date_range("2026-09-11", "2026-09-14")
MAIN_DAYS = pd.date_range("2026-09-15", "2026-09-18")


def build_pre():
    PRE_DIR.mkdir(parents=True, exist_ok=True)
    main_tags, aux_tags = epd.tag_lists()
    todo = [d for d in PRE_DAYS if not (PRE_DIR / f"{d:%Y-%m-%d}.csv").exists()]
    if not todo:
        return
    epd.fill_aux(list(PRE_DAYS), sleep_sec=5.0)              # 보조 12태그 — 캐시에 없는 날만 DB 에서
    aux = epd.load_aux(list(PRE_DAYS), aux_tags)
    for d in todo:
        df, note = epd.build_day(d, PRE_DAYS[0], PRE_DAYS[-1] + pd.Timedelta(days=1), main_tags, aux, aux_tags)
        p = PRE_DIR / f"{d:%Y-%m-%d}.csv"
        df.to_csv(p.with_suffix(".tmp"), float_format="%.10g", encoding="utf-8-sig")
        p.with_suffix(".tmp").replace(p)
        print(f"{d:%m-%d} {len(df):,}행 {df.index[0]:%H:%M:%S}~{df.index[-1]:%H:%M:%S} {note}", flush=True)


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":               # 해시 고정은 프로세스 시작 전에만 먹는다 — 고정해서 다시 띄운다
        import subprocess
        sys.exit(subprocess.run([sys.executable, __file__], env={**os.environ, "PYTHONHASHSEED": "0"}).returncode)
    t0 = time.time()
    build_pre()
    files = ([PRE_DIR / f"{d:%Y-%m-%d}.csv" for d in PRE_DAYS]
             + [rpr.RAW_DIR / f"{d:%Y-%m-%d}.csv" for d in MAIN_DAYS])
    part = OUT / "parts" / "_".join(PUMPS)
    rpr.run_group(PUMPS, files, part)                         # 하루마다 상태 저장 — 끊겨도 다시 실행하면 이어 돈다
    rpr.merge([part], files, OUT)
    print(f"끝 {(time.time() - t0) / 60:.1f}분 → {OUT}")


if __name__ == "__main__":
    main()
