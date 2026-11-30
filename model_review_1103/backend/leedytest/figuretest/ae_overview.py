"""14대 AE 잔차 결과를 한 표로 — figuretest/present/README.md

    python model_review_1103/backend/leedytest/figuretest/ae_overview.py

각 펌프 폴더(present/<펌프>/)의 *_구간별_요약.csv · *_입력대복원_기울기.csv · *_meta.json 을 읽는다 (ae_present.py 결과).
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PRESENT = HERE / "present"
PUMPS = ["P1", "I1", "P2", "I2", "P3", "I3", "P4", "I4", "P5", "I5", "P6", "I6", "P7", "I7"]
FEATURES = ["pump_resid", "r_phys", "t_self", "decel_half_sec", "release_half_sec", "ft_cv", "pt_std", "P0"]
KO = {"pump_resid": "펌프 잔차", "r_phys": "압력/기대", "t_self": "응답 시간", "decel_half_sec": "감속 반감",
      "release_half_sec": "압력 해제 반감", "ft_cv": "유량 흔들림", "pt_std": "압력 흔들림", "P0": "시작 전 압력"}


def md(t):
    cols = list(t.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    return "\n".join(out)


def main():
    rows, sl = [], []
    for p in PUMPS:
        d = PRESENT / p.lower()
        if not (d / f"{p.lower()}_meta.json").exists():
            continue
        meta = json.load(open(d / f"{p.lower()}_meta.json", encoding="utf-8"))
        per = pd.read_csv(d / f"{p.lower()}_구간별_요약.csv", encoding="utf-8-sig").set_index("구간")
        s = pd.read_csv(d / f"{p.lower()}_입력대복원_기울기.csv", encoding="utf-8-sig").set_index("feature")
        te = per.loc["테스트"]
        top = sorted(FEATURES, key=lambda f: -te[f"{f} 몫%"])[:2]
        rows.append({"펌프": f"[{p}]({p.lower()}/README.md)", "자동 운전 사이클": f"{meta['자동 운전']:,}",
                     "점수 중앙값 학습 / 보정 / 테스트": " / ".join(f"{per.loc[k, '점수 중앙값']:.3f}" for k in ("학습", "보정", "테스트")),
                     "창 알림 % 학습 / 보정 / 테스트": " / ".join(f"{per.loc[k, '창 알림 비율%']:.1f}" for k in ("학습", "보정", "테스트")),
                     "테스트 점수 몫 상위": " · ".join(f"{KO[f]} {te[f'{f} 몫%']:.0f}%" for f in top),
                     "운영 점수와 최대 차이": f"{meta['운영 점수와 최대 차이']:.4f}"})
        sl.append({"펌프": p, **{KO[f]: f"{s.loc[f, 'slope_all']:.2f}" for f in FEATURES}})
    text = f"""# 펌프 AE 잔차 — 14대 요약

> 만든 날 {pd.Timestamp.now():%Y-%m-%d} · 데이터 09-14 ~ 11-19 · 펌프별 그림·표는 각 폴더 (`p1/` … `i7/`)
> 재현: `figuretest/ae_replay.py --pump P1,I1,…` (운영 코드 재생, (펌프, 하루)씩 병렬) → `figuretest/ae_present.py --pump <펌프>` → `figuretest/ae_overview.py`

- **잔차** = AE 입력 x − AE 복원 x^ (표준화 단위). **AE 점수** = 관측된 피처 잔차²의 평균. 정의는 [`p1/README.md`](p1/README.md).
- 구간: 학습 ~09-27 · 보정 09-28 ~ 10-04 · 테스트 10-05 ~. 창 알림 % = 펌프 창 등급이 '알림'인 자동 운전 사이클 비율.
- 재생은 운영 `PumpRealtimeGroup` 그대로이고 경보 목록(`diag.alerts`)만 건너뛰었다 (작업 트리 `pump_diagnose.py` 의 `flowmeter_low` KeyError).
- P1 · P2 · P7 README 에는 그림을 보고 적은 관찰이 있다. 나머지는 숫자만 자동으로 뽑은 README 다.

## 점수와 창 알림

{md(pd.DataFrame(rows))}

## 입력 대 복원 기울기 (전체 기간)

1이면 AE 가 그 피처 입력을 그대로 복원한다 — 입력이 움직여도 잔차가 작다. 작을수록 입력 변화가 잔차로 남는다.

{md(pd.DataFrame(sl))}
"""
    (PRESENT / "README.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
