"""재생 사이클(운영 코드 출력) → 고장 전 피처 궤적.

입력: backend/leedytest/run_precursor_replay.py 결과 (leedytest/data/replay_precursor/)
출력:
  leedytest/data/replay_precursor/cycles_auto.pkl  자동 운전 사이클 전부 (대상 6대, 크기 때문에 git 밖)
  pump_check/precursor/daily.csv            펌프·일별 피처 편차 zn 중앙값, |zn|>1 비율, 알림 창 비율, 원값
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"c:/Users/Home/KTA/KTA_Train/model_review_1103/backend/leedytest/data/replay_precursor")
OUT = Path(__file__).parent
F8 = ["pump_resid", "r_phys", "t_self", "decel_half_sec", "release_half_sec", "ft_cv", "pt_std", "P0"]

parts = []
for f in ROOT.glob("*/*/cycles/*.csv.gz"):
    parts.append(pd.read_csv(f, encoding="utf-8-sig", low_memory=False))
c = pd.concat(parts, ignore_index=True)
c["t_start"] = pd.to_datetime(c.t_start, format="ISO8601")
c = c.sort_values(["pump", "t_start"]).drop_duplicates(["pump", "t_start"])
print(c.groupby(["pump", "mode"]).size().unstack(fill_value=0))
a = c[c["mode"] == "자동 운전"].copy()
a["day"] = a.t_start.dt.normalize()
a["alert"] = a.pump_level == "알림"
a.to_pickle(ROOT / "cycles_auto.pkl")

g = a.groupby(["pump", "day"])
d = g.size().rename("n").to_frame()
for f in F8:
    d[f"z_{f}"] = g[f"zn_{f}"].median()
    d[f"over_{f}"] = g[f"zn_{f}"].apply(lambda s: (s.abs() > 1).mean())
d["alert_frac"] = g.alert.mean()
for k in ["raw_r_phys", "raw_pump_resid", "raw_K", "raw_PT", "raw_FT", "raw_P0", "raw_t_self", "raw_ft_cv"]:
    d[k] = g[k].median()
d = d.reset_index()
d.to_csv(OUT / "daily.csv", index=False, float_format="%.4g")
print("days", d.day.nunique())
