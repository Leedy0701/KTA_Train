"""원시 펌프 CSV(pump_raw/YYYY-MM-DD.csv) → 구간 × 펌프 가동량 표.

Pump_BuildUp_<pump> 이 0→1 로 바뀐 횟수 = 그 구간 사이클 수.
진경고 계산에서 '그 펌프가 돈 구간'만 센다 (일요일·연휴는 안 돈다).

구간: 기본은 KST 하루(00~24시). --split 3,15 처럼 경계 시각을 주면 03~15시·15~03시 두 구간.
      분 단위는 --split 6:30,12:30,18:30 (마지막 구간은 다음 날 첫 경계까지).
period 열 = 구간 시작 시각.

사용: python operating_days.py <pump_raw 폴더> [<폴더> ...] -o operating_days.csv [--split 3,15]
"""
import argparse
from pathlib import Path

import pandas as pd

PUMPS = [f"{s}{i}" for s in "IP" for i in range(1, 8)]


def parse_split(s):
    """'3,15' 또는 '6:30,12:30,18:30' → 경계 시각(시, 소수 허용) 목록."""
    def hours(x):
        h, _, m = x.strip().partition(":")
        return int(h) + int(m or 0) / 60
    return sorted(hours(x) for x in s.split(",")) if s else [0]


def fmt_hour(h):
    return f"{int(h):02d}:{round(h % 1 * 60):02d}"


def period_start(ts, split):
    """시각(Series) → 그 시각이 속한 구간의 시작 시각. split = 경계 시각(시) 목록."""
    b0 = pd.Timedelta(hours=split[0])
    base = (ts - b0).dt.normalize() + b0
    out = base.copy()
    for b in split[1:]:
        cut = base + pd.Timedelta(hours=b - split[0])
        out = out.where(ts < cut, cut)
    return out


def counts(csv_path, split):
    cols = ["Time"] + [f"Pump_BuildUp_{p}" for p in PUMPS]
    df = pd.read_csv(csv_path, usecols=cols, encoding="utf-8-sig")
    per = period_start(pd.to_datetime(df["Time"], format="ISO8601"), split)
    rows = []
    for p in PUMPS:
        on = (df[f"Pump_BuildUp_{p}"] > 0).astype(int)
        rise = on.diff().fillna(on.iloc[0]) == 1
        n = rise.groupby(per).sum()
        rows += [{"period": k, "pump": p, "n_cycles": int(v)} for k, v in n.items()]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("-o", "--out", default="operating_days.csv")
    ap.add_argument("--split", help="구간 경계 시각, 예: 3,15")
    a = ap.parse_args()
    split = parse_split(a.split)
    files = {}
    for d in a.dirs:
        for f in sorted(Path(d).glob("????-??-??.csv")):
            files.setdefault(f.stem, f)  # 같은 날짜가 두 폴더에 있으면 먼저 준 폴더
    rows = []
    for stem in sorted(files):
        rows += counts(files[stem], split)
        print(stem, flush=True)
    # 날짜 파일 경계를 넘는 구간(예: 15~03시)은 두 파일에 나뉘어 있으니 합친다
    t = pd.DataFrame(rows).groupby(["period", "pump"], as_index=False)["n_cycles"].sum()
    t.to_csv(a.out, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
