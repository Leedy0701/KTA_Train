# 펌프 진경고 작업 노트

펌프 모델 경고가 너무 많이 뜬다. 그래서 **같은 경고가 며칠 동안 이어질 때만 "진경고"로 쓰는 규칙**을 찾고 있다.
마지막 갱신: 2026-11-20

---

## 1. 진경고 규칙

| 항목 | 내용 |
|---|---|
| 경고 단위 | **펌프 × 경고 사유**(`reason`, 기본). 또는 펌프 단위 |
| 구간 | 하루를 몇 개로 나눈 시간 칸 (`--split`). 예: `6:30,15:30` = 06:30~15:30 · 15:30~06:30 |
| 울린 구간 | 그 구간에 해당 경고 감지(`raised`/`updated`)가 한 번이라도 있음. `cleared`는 감지로 치지 않음 |
| 발생 | 울린 구간이 N개 연속(`--days N`)이면, N번째 구간의 첫 감지 시각에 진경고 발생. 중간에 한 구간이라도 비면 카운트 0 |
| 유지·해제 | 켜진 뒤 울리면 유지. 안 울려도 일단 유지. **2구간 연속으로 안 울리면**(`--grace 2`) 다음 구간 시작 시각에 해제 |
| 비가동 구간 | 펌프가 안 돈 구간(일요일·연휴·11/07)은 세지 않고 건너뜀. 사이클 수 표(`operating_*.csv`)로 판정 |

## 2. 지금까지 결과

### 2-1. 최적 조합 (운영 로그 10/15~11/15, 사건 P01~P04)

**2구간 06:30·15:30 (주·야간 교대) × 5구간 연속(2.5일) × 펌프 × 사유**

- P01~P04를 모두 탐지
- 진경고가 켜진 펌프-구간: 27.1%
- 진경고 19건

**탐지 정의:** 고장 시각 24시간 전에 관련 디바이스의 진경고가 켜져 있으면 탐지. 관련 디바이스는 `device_key`의 펌프와 헤드에 속한 펌프 전부다.

**순위:** ① 탐지 수 → ② 켜진 비율이 낮은 순. 분할 6종 × 2~4일 연속 × 단위 2개 = 94개 조합을 비교했다 → [sweep/결과.md](sweep/결과.md)

| 분할 | 최선 연속 | 탐지 | 진경고 켜진 비율 |
|---|---|---|---|
| 1구간 (하루) | 3 (3일) | 4/4 | 55.8% |
| 2구간 03:00·15:00 | 5 (2.5일) | 4/4 | 27.7% |
| **2구간 06:30·15:30** | **5 (2.5일)** | **4/4** | **27.1%** |
| 3구간 06:30·12:30·18:30 | 7 (2.33일) | 3/4 | 14.7% |
| 4구간 (식사·교대) | 9 (2.25일) | 1/4 | 7.3% |
| 8구간 (근무 구간) | — | 0/4 | 1.0~5.2% |

### 2-1b. 3구간 × "최근 W일 중 M구간 이상" (2026-11-25)

연속이 아니라 창 안에서 울린 횟수로 발생시키는 규칙이다. `true_warning.py --window`, `sweep_window.py`로 돌린다 → [sweep_window/결과.md](sweep_window/결과.md)

창별로 4/4를 탐지하는 조합 중 진경고 켜진 비율이 가장 낮은 것 (펌프 × 사유):

| 규칙 | 켜짐 | 진경고 건수 |
|---|---|---|
| 2일(6구간) 중 5구간 이상 | 25.6% | 29 |
| 3일(9구간) 중 6구간 이상 | 25.2% | 29 |
| 4일(12구간) 중 6구간 이상 | 27.3% | 34 |

M이 창 크기와 같으면 연속 규칙과 같다. 기존 스윕 값과 일치하는 것을 확인했다.

### 2-1c. 사건 8건 + 무작위 기준선 평가 (2026-11-25) — 위 순위는 우연 수준

- 재생 `replay_0914_1015`로 사건 P09~P12를 더해 8건으로 평가했다. 기준 시각만 무작위로 넣은 기대 탐지와 비교했다 → [eval/결과.md](eval/결과.md)
- **규칙 74개 모두 무작위와 구분되지 않는다(최소 p값 0.35).**
- 기존 최적 2구간 × 5는 5/8을 탐지했는데, 무작위 기대가 5.22다.
- 운영 기간에는 HD1·HD4에 진경고가 거의 늘 켜져 있어서, 무작위 시각도 93~96% 탐지로 잡힌다.
- 지금 탐지 정의로는 사건으로 규칙을 고를 수 없다. 탐지 정의를 바꾸거나, 오경고 양으로 정해야 한다.

### 2-2. 주의: 이 순위는 로그 시작 시각에 크게 좌우된다

운영 로그는 **10/15 18:58에 시작**한다. 그래서 P01·P02는 기준 시각(10/18 06:00, 10/19 00:10)까지 쌓을 수 있는 가동 구간 수에 상한이 있다.

| 분할 | 상한 (P01 / P02) |
|---|---|
| 1구간 | 3 |
| 2구간 | 5 |
| 3구간 | 7 |
| 4구간 | 5 |
| 8구간 | 14 |

연속 횟수가 이보다 크면 규칙과 상관없이 P01·P02를 탐지할 수 없다. 3구간 이상 분할이 4/4를 못 받은 주된 이유다. → 다음 할 일 ①에서 10/10부터 다시 돌려 이 제약을 없앤다.

### 2-3. 지금까지 만든 결과 폴더

| 폴더 | 분할 · 연속 |
|---|---|
| `true_warnings/` | 1구간 · 3일 |
| `true_warnings_half/` | 03·15 · 6구간 |
| `true_warnings_third/` | 06:30·12:30·18:30 · 9구간 |
| `true_warnings_best/` | **06:30·15:30 · 5구간 (최적)** |

- 각 폴더 안에 `by_reason/`, `by_pump/`가 있다.
- 각 폴더의 파일:
  - `summary.md`: 핵심 지표와 진경고 목록
  - `true_warnings.jsonl`: 진경고 로그(발생·해제 이벤트)
  - `true_warning_episodes.csv`: 진경고 1건 = 1행
  - `true_warning_periods.csv`: 구간별 상태

---

## 3. 다음 할 일

### ① 받은 원시 데이터로 경고를 10/10부터 다시 뽑기 (재생)

- **이유:** 운영 로그가 10/15 18:58에 시작해서 P01(10/18)·P02(10/19) 전에 연속이 쌓이지 못한다 (2-2).
- 원시 데이터 `backend/leedytest/data/pump_raw/`는 09/14~11/19가 있다.

```bash
# 7개 헤드 짝 병렬, 41일이면 약 1.5시간 (32일에 68분 걸렸음). --end 는 그날 미포함
python model_review_1103/backend/leedytest/run_pump_replay.py \
  --start 2026-10-10 --end 2026-11-20 \
  --out model_review_1103/backend/leedytest/data/replay_1010_1119
```

- 모델은 `backend.use("v2.1")`, 즉 `model_review_1103/backend` 코드 그대로다. 출력 `warnings.jsonl`은 운영 로그와 같은 형식이다.
- 재생 로그에는 줄마다 운영 로그에 없는 `diag_code`, `zn_med`, `evidence`(7개 진단 증거값)가 붙는다. ②에서 쓴다.

재생이 끝나면 **최적 조합**으로 진경고를 뽑는다.

```bash
cd leedy
python true_warning.py ../model_review_1103/backend/leedytest/data/replay_1010_1119 \
  -o true_warnings_replay1010/by_reason \
  --operating-days operating_periods_0630_1530.csv --min-cycles 50 \
  --split 6:30,15:30 --days 5 --grace 2 --start 2026-10-10 --end 2026-11-19 --unit reason
```

- `operating_periods_0630_1530.csv`는 이미 만들어 뒀다. 비가동 구간은 최대 28사이클, 가동 구간은 최소 90사이클이라 기준을 50으로 잡았다.
- 이 조합을 운영 로그에 돌려서 27.1%·19건이 재현되는 것까지 확인했다.

조합 전체를 다시 비교하려면 스윕을 돌린다. 사건 탐지도 같이 계산된다.

```bash
python sweep_split.py --warn-dir ../model_review_1103/backend/leedytest/data/replay_1010_1119 \
  --start 2026-10-10 --end 2026-11-19 --unit reason -o sweep_replay1010
```

### ② priority로 거르기 전의 원시 경고로 연속성 조사

지금 로그의 `reason`은 **두 번 걸러진 것**이다.

| 단계 | 코드 | 하는 일 |
|---|---|---|
| (a) | [pump_diagnose.py:84](../model_review_1103/backend/tools_yeji/pump_models/pump_diagnose.py#L84) `classify` | 7개 증거 중 **가장 큰 것 하나**를 진단 코드로 고름 (0.5 미만이면 `pattern`) |
| (a') | [pump_diagnose.py:158](../model_review_1103/backend/tools_yeji/pump_models/pump_diagnose.py#L158) | POL·ISO 짝이 같은 배관 저항 코드면 `head_*`로 묶음 |
| (b) | [Pump_Monitor.py:95](../model_review_1103/backend/tools_yeji/Pump_Monitor.py#L95) `_held_warnings` | 펌프에 유지 중인 사유가 여럿이면 **priority가 가장 작은 하나**만 로그에 냄 |

할 일:
1. ①의 재생 로그 `evidence`에서 **증거 ≥ 0.5(`E`)인 코드를 전부** 감지로 펼친다. 감지 1줄이 사유 여러 개가 되고, (a)·(b) 전 단계가 된다.
   - `flowmeter_low ≥ 5`면 `flowmeter_fail`이다.
   - `head_*`는 같은 시각의 짝 펌프 줄과 맞춰서 만든다.
2. 펼친 감지로 `true_warning.py` / `sweep_split.py`를 다시 돌린다. 진단 코드가 날마다 바뀌어 연속이 끊기던 경우가 이어지는지 본다.
   - 구현 아이디어: `load_detections`에 `--raw-codes` 옵션을 추가해 `evidence`를 펼친다.
3. (b)만 풀어서 보고 싶으면 재생 스크립트에서 `Pump_Monitor._hold`의 (펌프, 사유) 전체를 따로 기록하게 해야 한다. 지금 재생 출력에는 없다.

### ③ 같이 확인할 것

- 로그 기간 안의 다른 사건 P05(11/14)·P06(11/13)은 지금 순위에 안 넣고 참고로만 본다(`--ref-ids`). 넣을지 정해야 한다.
- 진경고 켜진 비율이 27%면, 아무 시각에나 관련 펌프 2~4개 중 하나는 켜져 있을 확률이 꽤 높다. 무작위 시각을 기준으로 넣은 탐지율(기준선)도 같이 보면 해석에 도움이 된다.

---

## 4. 파일

| 파일 | 하는 일 |
|---|---|
| [true_warning.py](true_warning.py) | 경고 로그(폴더 또는 파일) → 진경고 로그. `--split`, `--days`, `--grace`, `--unit`, `--operating-days`, `--min-cycles`, `--start`, `--end` |
| [operating_days.py](operating_days.py) | 원시 펌프 CSV → 구간 × 펌프 사이클 수 표 (`--split`) |
| [sweep_split.py](sweep_split.py) | 분할 × 연속 횟수 전 조합 → 탐지·켜진 비율 비교. 사이클 캐시 `cache/cycle_starts.pkl` |
| [eval_rules.py](eval_rules.py) | 운영 + 재생 사건 8건으로 전 규칙 평가 (탐지·무작위 기대·개선·무관 진경고). p값은 `eval/eval_reason.csv` |
| [true_warning_vs_incident.py](true_warning_vs_incident.py) | 규칙별 진경고가 사건과 연결됐는지 (`incident_check/true_vs_incident.csv`) |
| [sweep_window.py](sweep_window.py) | 3구간 분할 × "최근 W일 중 M구간 이상" 전 조합 비교 (`--window-days 2,3,4`) |
| [incident_true_check.py](incident_true_check.py) | 사건별: 고장 24h 전까지 관련 디바이스 진경고가 있었나 (`RUNS`에 결과 폴더 추가) |
| `operating_days.csv`, `operating_periods_*.csv` | 가동 구간 표. 파일 이름 = 분할 |
| `incident_check/true_warning_1day_before.csv` | 3가지 분할의 사건별 진경고 표 |
| `incident_check/결과_P01_P04.md`, `incident_check.py` | (참고) 원인 적중까지 판단을 넣은 이전 버전. 요청 범위 밖이라 쓰지 않음 |

### 입력 데이터

| 데이터 | 위치 |
|---|---|
| 운영 경고 로그 | `model_review_1103/warning/predictive_warnings/warnings.jsonl*` (10/15 18:58 ~ 11/16 08:47, 파일끼리 줄이 겹쳐서 같은 줄은 한 번만 씀) |
| 사건 라벨 | `model_review_1103/pump_check/labels_incidents.csv` |
| 원시 펌프 데이터 | `model_review_1103/backend/leedytest/data/pump_raw/` (09/14~11/19), `pump_raw_pre/` (09/11~09/14) |
| 이전 재생 결과 | `model_review_1103/backend/leedytest/data/replay_0914_1015/` 등 |
