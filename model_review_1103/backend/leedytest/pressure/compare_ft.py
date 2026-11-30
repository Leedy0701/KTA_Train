"""기대 압력 PT = c0 + R·μ·Q + K·Q² 에서 Q 만 기대 유량(Hz × r) → 실측 유량(FT) 으로 바꾸면.

    python model_review_1103/backend/leedytest/pressure/compare_ft.py

세 가지 (데이터·지표는 eval_pressure.py 와 같음)
- ops_Qe : 운영 계수 그대로, Q = Hz × r            (= 운영 r_phys)
- ops_Qm : 운영 계수 그대로, Q = 실측 FT           (식에 넣는 값만 바꿈)
- fit_Qm : Q = 실측 FT 로 계수를 다시 맞춤 (건강 사이클, _robust_lstsq)
비율 = 실측 PT ÷ 기대 PT. 출력 compare_ft.csv, 06_실측유량_비교.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_pressure as ev  # noqa: E402

KO = {"ops_Qe": "원래 (운영 계수, Q = Hz×r)", "ops_Qm": "유량만 바꿈 (운영 계수, Q = 실측 FT)",
      "fit_Qm": "유량 바꾸고 다시 맞춤 (Q = 실측 FT)"}
COL = {"ops_Qe": "#2a78d6", "ops_Qm": "#a3a29d", "fit_Qm": "#eb6834"}


def expected_ops(d, b, q):
    c = b["pt_coef"]
    return c[0] + c[1] * d.mu_rel.to_numpy() * q + c[2] * q ** 2


def score(d, ratio):
    h = d.healthy.to_numpy()
    va = h & (d.split == "val").to_numpy()
    te = (d.split == "test").to_numpy()
    pt = d.PT.to_numpy()
    exp = pt / ratio
    out = {f"fit_{k}": v for k, v in ev.metrics(d[h], pt[h], exp[h]).items()}
    out["fit_hz_range_%p"], _ = ev.hz_level_range(d[h], ratio[h], 200)
    out["fit_temp_slope_%/C"] = ev.temp_slope(d[h], ratio[h])
    if va.sum() > 200:
        out.update({f"val_{k}": v for k, v in ev.metrics(d[va], pt[va], exp[va]).items()})
    out["test_daily_hz_range_%p"], _ = ev.daily_hz_range(d[te], ratio[te])
    out["test_spread_%"] = ev.spread(ratio[te]) * 100
    return out


def main():
    c = pd.read_pickle(ev.SRC)
    rows = []
    for p in ev.PUMPS:
        d, b = ev.load_pump(c, p)
        qe, qm = (d.Hz * b["r"]).to_numpy(), d.FT.to_numpy()
        r1 = d.PT.to_numpy() / expected_ops(d, b, qe)
        r2 = d.PT.to_numpy() / expected_ops(d, b, qm)
        out, _, r3, _ = ev.evaluate(d, b, "old", "Qm")          # 다시 맞춤 (q = FT/1000 단위 계수)
        for name, r in (("ops_Qe", r1), ("ops_Qm", r2)):
            rows.append({"pump": p, "material": b["material"], "how": name, **score(d, r)})
        s3 = score(d, r3)
        s3.update({k: out[k] for k in out if k.startswith("val_")})   # 다시 맞춤은 학습→보정 예측으로
        rows.append({"pump": p, "material": b["material"], "how": "fit_Qm", **s3})
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "compare_ft.csv", index=False, encoding="utf-8-sig")

    mets = [("fit_spread_%", "맞춘 구간 비율 퍼짐 (%)"), ("fit_rmse_bar", "맞춘 구간 RMSE (bar)"),
            ("fit_hz_range_%p", "맞춘 구간 Hz 단계 사이 편향 (%p)"), ("val_rmse_bar", "맞추지 않은 구간(보정 건강일) RMSE (bar)"),
            ("test_daily_hz_range_%p", "테스트 하루 안 Hz 단계 사이 편향 (%p)")]
    fig, axes = plt.subplots(len(mets), 1, figsize=(14, 2.5 * len(mets)), sharex=True)
    x = np.arange(len(ev.PUMPS))
    for ax, (m, title) in zip(axes, mets):
        for k, how in enumerate(KO):
            v = R[R.how == how].set_index("pump").reindex(ev.PUMPS)[m]
            ax.bar(x + (k - 1) * 0.27, v, 0.25, color=COL[how], label=KO[how], zorder=2)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#ecebe7", lw=0.6)
    axes[0].legend(fontsize=8, frameon=False, ncol=3, loc="upper left")
    axes[-1].set_xticks(x, [f"{p}\n{R[R.pump == p].material.iloc[0]}" for p in ev.PUMPS], fontsize=9)
    plt.rcParams["font.family"] = "Malgun Gothic"
    fig.suptitle("기대 압력 2차식에서 기대 유량 → 실측 유량 (막대 낮을수록 좋음, 로그 축)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "06_실측유량_비교.png", dpi=100)
    pd.set_option("display.width", 250)
    cols = ["pump", "how", "fit_spread_%", "fit_rmse_bar", "fit_r2", "fit_hz_range_%p", "fit_temp_slope_%/C", "val_rmse_bar",
            "val_spread_%", "test_daily_hz_range_%p", "test_spread_%"]
    print(R[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    main()
