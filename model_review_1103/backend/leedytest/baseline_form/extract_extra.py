"""기준선 식 검증용 추가 원시 데이터 — 원래 학습 시작일(09-10)과 11-20 ~ 현재.

    python model_review_1103/backend/leedytest/baseline_form/extract_extra.py

extract_pump_data.py 를 그대로 쓰고 출력 폴더만 바꾼다 (기존 data/pump_raw 는 건드리지 않는다).
- 09-10           → data/pump_raw_pre/   (09-11 ~ 09-14 와 같은 폴더, 하루 통째)
- 11-20 ~ 11-27   → data/pump_raw_post/
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import extract_pump_data as epd  # noqa: E402

if __name__ == "__main__":
    for out, s, e in ((HERE.parent / "data" / "pump_raw_pre", "2026-09-10 00:00", "2026-09-11 00:00"),
                      (HERE.parent / "data" / "pump_raw_post", "2026-11-20 00:00", "2026-11-27 00:00")):
        epd.OUT_DIR = out
        epd.main(s, e, 5.0, False)
