"""기준선 식 후보 — 정의 · 맞추기 · 잔차. 다른 스크립트가 불러 쓴다.

운영 식 (backend tools_yeji/pump_models/pump_params.PumpBaseline — HDI_MODEL/new_pump_preprocessor 와 같은 식):
    pump_resid = (FT/Hz ÷ 기대 FT/Hz − 1) × 100
        POL 기대 FT/Hz = a + b·h + c·h² + d·(μ−1)          h = Hz/1000
        ISO 기대 FT/Hz = a + b·(PT/Hz×1000)/μ
    r_phys     = PT ÷ (c + R·μ·FT_e + K·FT_e²)            FT_e = Hz × r,  r = 맞춘 구간 FT/Hz 중앙값

맞추는 규칙은 HDI_MODEL/baseline/make_baselines.fit_pump 와 같다 (식만 바꾼다)
- 데이터: 알람·정지·수집 간격 제외, FT·Hz > 0, 펌프의 주된 안정 출처, 테스트(10-05~) 전, 09-27·P7 유량계 이벤트 제외
- 펌프식: 위 전부, _robust_lstsq (5·MAD 밖 한 번 빼고 다시)
- 압력식: 그중 운영 기준선 JSON 의 pt_fit(건강일·기준 수준)으로 고른 "평소 배관 상태" 시간 — 원래 고른 날 그대로
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LEEDY = HERE.parent
BACKEND = LEEDY.parent
ROOT = BACKEND.parent.parent                         # KTA_Train
HDI = ROOT / "HDI_MODEL"
for p in (HDI, HDI / "baseline", HDI / "cycle_ae"):
    sys.path.insert(0, str(p))

import make_baselines as mb  # noqa: E402

BASE_DIR = BACKEND / "models" / "pump_cycle" / "baseline"
CYCLES = LEEDY / "data" / "baseline_form" / "cycles_all.pkl"
ORDER = ["P1", "I1", "P2", "I2", "P3", "I3", "P4", "I4", "P5", "I5", "P6", "I6", "P7", "I7"]
VAL_START, TEST_START = pd.Timestamp(mb.VAL_START), pd.Timestamp(mb.TEST_START)

# --------------------------------------------------------------------------- #
# 식 — 설계행렬 (y = FT/Hz 또는 PT)
# --------------------------------------------------------------------------- #
PUMP_FORMS = {
    "const":   ("상수 r",                    lambda h, mu, q: [np.ones_like(h)]),
    "quad_mu": ("Hz 2차 + 점도 (POL 운영)",   lambda h, mu, q: [np.ones_like(h), h, h ** 2, mu - 1]),
    "quad":    ("Hz 2차 (점도 없음)",         lambda h, mu, q: [np.ones_like(h), h, h ** 2]),
    "leak_mu": ("누설 PT/Hz/μ (ISO 운영)",    lambda h, mu, q: [np.ones_like(h), q / mu]),
    "leak":    ("누설 PT/Hz (점도 없음)",     lambda h, mu, q: [np.ones_like(h), q]),
}
PT_FORMS = {
    "pt_mu": ("c + R·μ·FT_e + K·FT_e² (운영)", lambda fte, mu: [np.ones_like(fte), mu * fte, fte ** 2]),
    "pt":    ("c + R·FT_e + K·FT_e² (점도 없음)", lambda fte, mu: [np.ones_like(fte), fte, fte ** 2]),
}
OPS_PUMP = {"POL": "quad_mu", "ISO": "leak_mu"}
OPS_PT = "pt_mu"


def robust_lstsq(X, y, k=5.0, floor=0.005):
    """HDI_MODEL/new_pump_preprocessor._robust_lstsq 와 같다."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    rel = y / (X @ coef) - 1.0
    mad = np.median(np.abs(rel - np.median(rel))) * 1.4826
    keep = np.abs(rel - np.median(rel)) <= max(k * mad, floor)
    coef = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
    return coef, keep


def pump_X(form, d):
    """form: PUMP_FORMS 키, 또는 점도 지수 격자 "leak^n" (a + b·q/μⁿ) · "quad^n" (a + b·h + c·h² + d·(μⁿ − 1))."""
    h = d.Hz.to_numpy(float) / 1000.0
    mu = d.mu_rel.to_numpy(float)
    q = d.PT.to_numpy(float) / d.Hz.to_numpy(float) * 1000.0
    if form.startswith("leak^"):
        n = float(form[5:])
        return np.column_stack([np.ones_like(h), q / mu ** n])
    return np.column_stack(PUMP_FORMS[form][1](h, mu, q))


def pt_X(form, d, r):
    """form: PT_FORMS 키, 또는 격자 "pt^m" (c + R·μᵐ·FT_e + K·FT_e²)."""
    fte = d.Hz.to_numpy(float) * r
    mu = d.mu_rel.to_numpy(float)
    if form.startswith("pt^"):
        m = float(form[3:])
        return np.column_stack([np.ones_like(fte), mu ** m * fte, fte ** 2])
    return np.column_stack(PT_FORMS[form][1](fte, mu))


# --------------------------------------------------------------------------- #
# 데이터
# --------------------------------------------------------------------------- #
_ALL = None


def all_cycles():
    global _ALL
    if _ALL is None:
        c = pd.read_pickle(CYCLES)
        c["t_start"] = pd.to_datetime(c.t_start)
        c["flag_any"] = c.flag_any.astype(bool)
        _ALL = c
    return _ALL


def base_json(pump):
    return json.load(open(BASE_DIR / f"{pump}.json", encoding="utf-8"))


def load_all(pump):
    """make_baselines.load_all_cycles 와 같은 집합 (모든 안정 출처) + day·excluded·split."""
    c = all_cycles()
    c = c[(c.pump == pump) & ~c.flag_any].dropna(subset=["FT", "PT", "Hz", "mu_rel"])
    c = c[(c.FT > 0) & (c.Hz > 0)].copy()
    return mb.mark(c, pump)


def fit_sets(pump):
    """→ (주된 출처 사이클 전체 c, 주된 출처 src, 펌프식 후보 cand, 압력식 마스크(cand 기준), 운영 JSON)."""
    b = base_json(pump)
    a = load_all(pump)
    src = mb.main_src(a)
    c = a[a.steady_src == src].copy()
    cand = c[(c.split != "test") & ~c.excluded]
    pt_mask = mb.healthy_from_fitted(cand, b["fitted_on"]["pt_fit"])
    return c, src, cand, pt_mask, b


class Baseline:
    """식 하나의 조합 (펌프식, 압력식) 을 맞춘 결과."""

    def __init__(self, pump, material, pump_form, pt_form, cand, pt_mask):
        self.pump, self.material, self.pump_form, self.pt_form = pump, material, pump_form, pt_form
        self.r = float(np.median(cand.FT / cand.Hz))
        self.pump_coef, keep = robust_lstsq(pump_X(pump_form, cand), (cand.FT / cand.Hz).to_numpy())
        pc = cand[pt_mask.to_numpy()]
        self.pt_coef, _ = robust_lstsq(pt_X(pt_form, pc, self.r), pc.PT.to_numpy())
        self.n_pump, self.n_pt, self.n_out = int(len(cand)), int(len(pc)), int((~keep).sum())

    def expected_fthz(self, d):
        return pump_X(self.pump_form, d) @ self.pump_coef

    def expected_pt(self, d):
        return pt_X(self.pt_form, d, self.r) @ self.pt_coef

    def add(self, d):
        """운영 add_baseline_features 와 같은 세 컬럼을 이 식으로."""
        d = d.copy()
        d["FT_e"] = d.Hz * self.r
        d["pump_resid"] = (d.FT_Hz / self.expected_fthz(d) - 1.0) * 100.0
        d["r_phys"] = d.PT / self.expected_pt(d)
        return d


def ops_check(pump):
    """운영 식(quad_mu/leak_mu + pt_mu)을 이 데이터로 다시 맞춘 계수 vs 운영 JSON 계수."""
    c, src, cand, pt_mask, b = fit_sets(pump)
    bl = Baseline(pump, b["material"], OPS_PUMP[b["material"]], OPS_PT, cand, pt_mask)
    return {"pump": pump, "n_pump": bl.n_pump, "n_pump_ops": b["fitted_on"]["pump_fit"]["n"],
            "n_pt": bl.n_pt, "n_pt_ops": b["fitted_on"]["pt_fit"]["n"], "r": bl.r, "r_ops": b["r"],
            "pump_coef": np.round(bl.pump_coef, 6).tolist(), "pump_coef_ops": np.round(b["pump_coef"], 6).tolist(),
            "pt_coef": np.round(bl.pt_coef, 6).tolist(), "pt_coef_ops": np.round(b["pt_coef"], 6).tolist()}
