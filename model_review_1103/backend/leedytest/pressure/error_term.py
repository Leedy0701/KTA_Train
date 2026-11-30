"""오차항 후보 비교 — 기존 2차식(Q = 실측 FT) 위에 오차항을 얹었을 때 기대 압력이 얼마나 나아지나.

    python model_review_1103/backend/leedytest/pressure/error_term.py

기본식: PT = A·Q² + B·μ·Q + C (Q = 실측 FT, _robust_lstsq). 오차항은 기본식 잔차(실측 PT − 기본식)에 2단계로 맞춘다.
후보
- none      : 오차항 없음
- hz1, hz2  : a + b·h (+ c·h²), h = Hz/1000
- exp       : a + D·e^(E·(h − h0))   (E 격자 탐색)
- level     : Hz 단계별 잔차 중앙값 표 (학습에 20사이클 미만인 단계·새 단계 → 0)
- ftsv      : a + b·(FT/SV − 1)        (실측 유량 ÷ 목표 유량 — 잔차를 많이 설명한 변수)
- level_ftsv: level + ftsv
참고: 기존 2차식 Q = Hz × r (운영 방식, 오차항 없음)
학습·평가: compare_refit.py 와 같다 (운영 기준선 건강일, 일 단위 5겹 교차검증 — 접힘마다 기본식·오차항을 다시 맞춤, 테스트 10-05 ~).
테스트에서 학습에 없던 Hz 단계(학습 20사이클 미만) 사이클의 RMSE 를 따로 낸다 (외삽 확인).
출력: error_term.csv, 10_오차항_비교.png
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

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
TERMS = ["none", "hz1", "hz2", "exp", "level", "ftsv", "level_ftsv"]
KO = {"base_Qe": "참고: 2차식 Q=Hz×r", "none": "오차항 없음", "hz1": "Hz 1차", "hz2": "Hz 2차", "exp": "지수 D·e^(E·Hz)",
      "level": "Hz 단계별 표", "ftsv": "FT/SV 1차", "level_ftsv": "단계별 표 + FT/SV"}
EGRID = np.r_[np.linspace(-8, -0.05, 40), np.linspace(0.05, 8, 40)]
MIN_LEVEL = 20


def base_X(d, q):
    qq = d[q].to_numpy()
    return np.c_[np.ones_like(qq), d.mu_rel.to_numpy() * qq, qq ** 2]


def lstsq_trim(X, y, k=5.0):
    c = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ c
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    keep = np.abs(r - np.median(r)) <= max(k * mad, 1e-6)
    return np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]


class Term:
    def __init__(self, kind):
        self.kind = kind

    def _X(self, d):
        h = d.Hz.to_numpy() / 1000
        one = np.ones_like(h)
        if self.kind == "hz1":
            return np.c_[one, h]
        if self.kind == "hz2":
            return np.c_[one, h, h * h]
        if self.kind in ("ftsv", "level_ftsv"):
            return np.c_[one, d.FT_SV.to_numpy() - 1]
        raise KeyError

    def fit(self, d, r):
        k = self.kind
        if k == "none":
            return self
        if k in ("level", "level_ftsv"):
            g = pd.Series(r, index=d.index).groupby(d.Hz.round()).agg(["median", "size"])
            self.table = g[g["size"] >= MIN_LEVEL]["median"].to_dict()
            r = r - self._level(d)
            if k == "level":
                return self
        if k == "exp":
            self.h0 = float(np.median(d.Hz)) / 1000
            best = None
            for E in EGRID:
                X = np.c_[np.ones(len(d)), np.exp(E * (d.Hz.to_numpy() / 1000 - self.h0))]
                c = lstsq_trim(X, r)
                s = np.mean((r - X @ c) ** 2)
                if best is None or s < best[0]:
                    best = (s, E, c)
            _, self.E, self.c = best
            return self
        self.c = lstsq_trim(self._X(d), r)
        return self

    def _level(self, d):
        return d.Hz.round().map(self.table).fillna(0.0).to_numpy()

    def predict(self, d):
        k = self.kind
        if k == "none":
            return np.zeros(len(d))
        if k == "level":
            return self._level(d)
        if k == "exp":
            return self.c[0] + self.c[1] * np.exp(self.E * (d.Hz.to_numpy() / 1000 - self.h0))
        out = self._X(d) @ self.c
        return out + (self._level(d) if k == "level_ftsv" else 0)


def fit_predict(tr, te, q, kind):
    cb, _ = ev.robust_lstsq(base_X(tr, q), tr.PT.to_numpy())
    t = Term(kind).fit(tr, tr.PT.to_numpy() - base_X(tr, q) @ cb)
    return base_X(te, q) @ cb + t.predict(te)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    c = pd.concat([pd.read_pickle(ev.SRC), pd.read_pickle(ev.LEEDY / "data" / "pressure" / "cycles_early.pkl")],
                  ignore_index=True).drop_duplicates(subset=["pump", "t_start"])
    rows = []
    for p in ev.PUMPS:
        d, b = ev.load_pump(c, p)
        d = d[d.FT_SV.notna()]
        f, te = d[d.healthy], d[d.split == "test"]
        days = np.sort(f.day.unique())
        fid = f.day.map({x: i % 5 for i, x in enumerate(days)}).to_numpy()
        seen = set(k for k, v in f.Hz.round().value_counts().items() if v >= MIN_LEVEL)
        new = ~te.Hz.round().isin(seen).to_numpy()
        for kind, q in [("base_Qe", "Qe")] + [(k, "Qm") for k in TERMS]:
            kk = "none" if kind == "base_Qe" else kind
            cv = np.full(len(f), np.nan)
            for i in range(5):
                tr = fid != i
                cv[~tr] = fit_predict(f[tr], f[~tr], q, kk)
            et = fit_predict(f, te, q, kk)
            pt_f, pt_t = f.PT.to_numpy(), te.PT.to_numpy()
            r = {"pump": p, "term": kind, "cv_rmse_bar": rmse(pt_f, cv), "cv_spread_%": ev.spread(pt_f / cv) * 100}
            r["cv_hz_range_%p"], _ = ev.hz_level_range(f, pt_f / cv, 200)
            r["test_rmse_bar"] = rmse(pt_t, et)
            r["test_daily_hz_range_%p"], _ = ev.daily_hz_range(te, pt_t / et)
            r["test_new_level_cycles"] = int(new.sum())
            r["test_new_level_rmse_bar"] = rmse(pt_t[new], et[new]) if new.any() else np.nan
            r["test_seen_level_rmse_bar"] = rmse(pt_t[~new], et[~new])
            rows.append(r)
        print(p, "done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "error_term.csv", index=False, encoding="utf-8-sig")

    order = ["base_Qe"] + TERMS
    cols = ["#a3a29d", "#0b0b0b", "#b9d3f2", "#2a78d6", "#6250d6", "#eb6834", "#1baf7a", "#008300"]
    mets = [("cv_rmse_bar", "교차검증 RMSE (bar)"), ("cv_hz_range_%p", "교차검증 Hz 단계 편향 (%p)"),
            ("test_daily_hz_range_%p", "테스트 하루 안 Hz 단계 편향 (%p)"), ("test_new_level_rmse_bar", "테스트 — 학습에 없던 Hz 단계 사이클 RMSE (bar)")]
    fig, axes = plt.subplots(len(mets), 1, figsize=(16, 2.9 * len(mets)), sharex=True)
    x = np.arange(len(ev.PUMPS))
    w = 0.11
    for ax, (m, title) in zip(axes, mets):
        for k, (t, col) in enumerate(zip(order, cols)):
            v = R[R.term == t].set_index("pump").reindex(ev.PUMPS)[m]
            ax.bar(x + (k - 3.5) * w, v.clip(upper=np.nanpercentile(R[m], 97) * 1.2), w * 0.92, color=col, label=KO[t], zorder=2)
        ax.set_title(title + " — 막대 위쪽은 상위 3% 값에서 잘림", loc="left", fontsize=9.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#ecebe7", lw=0.6)
    axes[0].legend(fontsize=8, frameon=False, ncol=8, loc="upper left")
    axes[-1].set_xticks(x, ev.PUMPS)
    fig.suptitle("오차항 후보 비교 — 기본식 A·Q² + B·μ·Q + C (Q = 실측 FT) + 오차항, 같은 학습 데이터 (낮을수록 좋음)", x=0.01, ha="left",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(HERE / "10_오차항_비교.png", dpi=100)

    pd.set_option("display.width", 260)
    for m in ["cv_rmse_bar", "cv_hz_range_%p", "test_daily_hz_range_%p", "test_new_level_rmse_bar"]:
        print("\n==", m)
        print(R.pivot(index="pump", columns="term", values=m).reindex(index=ev.PUMPS, columns=order).round(2).to_string())
    print("\n테스트 중 학습에 없던 Hz 단계 사이클 수:", R[R.term == "none"].set_index("pump").test_new_level_cycles.to_dict())


if __name__ == "__main__":
    main()
