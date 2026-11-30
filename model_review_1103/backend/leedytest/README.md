# leedytest — 운영 펌프 모델 과거 데이터 재생

운영 백엔드(`model_review_1103/backend`)는 **읽기만** 한다. 백엔드 관련 작업 파일과 결과는 전부 이 폴더에 둔다.
`data/`는 수 GB라 git에서 뺐다(`.gitignore`). 스크립트로 다시 만들 수 있다.

## 순서

| 단계 | 스크립트 | 결과 |
|---|---|---|
| 1. 데이터 추출 | `extract_pump_data.py` | `data/pump_raw/YYYY-MM-DD.csv` (67일, 90태그) |
| 2. 펌프 모델에 그대로 넣기 + 3. 경고 추출 | `run_pump_replay.py` | `data/replay/` (병렬), `data/replay_serial/` (`--serial`) |
| (사건 조사용) HD4 09-11 부터 | `run_hd4_pre_replay.py` | `data/pump_raw_pre/` (09-11 ~ 09-14 하루 통째), `data/replay_hd4_0911/` |

기간: 2026-09-14 07:00 ~ 2026-11-20 00:00 (KST).

### HD4 앞당긴 재생 — `run_hd4_pre_replay.py`

- 목적: P07(09-13 HD4 유압)·P08(09-14 09:56 P7 샤프트 파손)의 고장 전 7일을 보려고 P7·I7 만 09-11 부터 돌린다.
  기본 재생은 09-14 07:00 부터라 P08 앞이 3시간뿐이다. 캐시(`cache/raw/pump`)가 09-11 부터 있다.
- 입력: 09-11 ~ 09-14 는 `data/pump_raw_pre/`에 `extract_pump_data.build_day`로 하루 통째 새로 만든다(09-14 도 00:00 부터).
  09-15 ~ 09-18 은 `data/pump_raw/` 그대로. 보조 태그 09-11 ~ 13 은 이때 DB 에서 받아 캐시에 보탰다.
- 첫 틱(09-11 00:00:00 ~ 00:01:37, P7 정지 중) 보조 태그가 비어 "감시 태그 없음" 경고가 한 번 찍힌다. 판정에는 영향 없다.
- 결과 형식은 `run_pump_replay.py`와 같다. 경고 번호(`R####`)는 이 재생 안의 번호라 기본 재생과 다르다(P7 교체 뒤 경고: 여기 R0003 = 기본 R0007).
- 기본 재생과 비교(09-14 07:00 ~ 09-18, P7·I7 사이클 33,127개)
  - 사이클 목록·모드·사이클 등급: 모두 같다.
  - 점수: 첫 사이클 하나만 다르다(I7 07:00:41, 22.28 vs 22.30). 기본 재생은 07:00부터 들어와 그 사이클 앞부분이 잘렸다.
  - 펌프 창 등급: 09-14 07:10 ~ 07:16의 17개만 다르다. 앞 이틀을 거쳐 온 창이 이미 차 있어서다.
  - 그 결과 I7 첫 경고가 여기서는 09-12 06:59부터 이어진다(기본 재생은 09-14 07:17 R0003).

## 1. 데이터 추출 — `extract_pump_data.py`

- 태그 90개: 펌프 고유 70(BuildUp·SV·Hz·FT·PT × 14대) + 탱크 온도 `TK_Temp_PV_*` 8 + 사출 `Shot_Injection_*` 7
  + 알람 비트 4 + `Auto_Running_PL`. 탱크 온도·가동 플래그는 백엔드가 별칭으로 받는 이름 그대로다.
- 기존 추출을 먼저 쓴다: `model_review_1103/cache/raw/pump/*.csv`(펌프·탱크), `cache/raw/pump_replay_aux/*.pkl.xz`(보조 12).
  빈 곳만 현장 DB에서 받아 같은 캐시에 보탠다.
- 보조 태그는 펌프 0.5초 틱 시각에 앞 값으로 채워 붙인다 (기록 시각이 틱 시각의 부분집합이라 행이 늘지 않는다).
- 값은 PLC 원시값 그대로, `Time`은 naive KST.
- 로그: `data/extract_log.txt`.

데이터 특이사항 (원본 그대로)
- 09-26 18시 ~ 09-27 11시, 09-15 0시대: 틱 간격 2.1초(백엔드 진단 모드 구간으로 보임) → 모델이 "수집 간격"으로 판정에서 뺀다.
- 3초 넘는 공백 17일. 긴 것: 10-15 11.4분, 10-26 5.4분. 모델은 공백에서 사이클 추적을 새로 시작한다.

## 2·3. 재생과 경고 — `run_pump_replay.py`

진입점은 운영과 같은 `PumpMonitor.check(live_data, now)`. 전처리 → 채점 → 창 판정 → 진단 → 근무 단위 유지(hold)까지 운영 코드다.
근무표는 `model_review_1103/shared/operation.json`.

재생이라 바꾼 것 (판정에는 영향 없음)
- 경보 최초 발생 시각(`time`)을 벽시계 대신 재생 시각으로 찍는다 (`ReplayRegistry`).
- 판정 기록 보관 개수 제한을 풀고 하루마다 파일로 내보낸다.
- 운영의 재시작·진단 모드 공백은 데이터에 있는 만큼만 반영된다 (백엔드가 끊김 없이 돌았다고 가정).

병렬(기본) vs `--serial`
- 병렬: 같은 헤드 POL·ISO 짝(P1·I1 … P7·I7)마다 프로세스 하나. 펌프 사이 상태는 헤드 짝 묶기(같은 프로세스라 그대로)와
  "같은 시각 다른 펌프 n대도 같은 판정" 문구 꼬리뿐이다.
- 09-14 ~ 09-15 앞쪽 4만 틱 비교: 사이클 판정 7,008건 동일, 경고 이벤트는 문구 꼬리가 바뀐 `updated` 2건만 차이.
- `--serial`은 14대를 한 프로세스로 돌려 운영과 완전히 같다 (문구 꼬리 포함). 느리다.

이어 돌리기
- 헤드 짝마다 하루가 끝날 때 상태를 `parts/<짝>/state.pkl`에 저장한다. 중간에 끊겨도 같은 명령을 다시 실행하면 마지막으로 끝난 날 다음부터 이어 돈다.
  처음부터 다시 하려면 `--fresh`. 3일 구간으로 "한 번에" vs "끊고 이어서"를 비교해 결과 파일이 모두 같음을 확인했다.
- 작업 프로세스의 문자열 해시를 고정한다(`PYTHONHASHSEED=0`). 운영 창 판정의 이유 최빈값이 동률일 때 실행마다 달라지는 것을 막는다
  (사이클 기록의 `window_reason` 문구만 해당, 경고 여부·사유와 무관).

### 결과 파일 (`data/replay*/`)

| 파일 | 내용 |
|---|---|
| `warnings.jsonl` | 운영 `warnings.jsonl`과 같은 형식의 경고 이벤트(`raised`/`updated`/`cleared`) + `ts_kst`. 운영 로그와 바로 비교할 수 있다 |
| `warning_episodes.csv` | 경고 한 건 = 한 행. `raised_kst` ~ `cleared_kst`, 첫 사유·문구, 사유 목록, 최고 등급. `cleared_kst` 빈칸 = 재생 끝까지 떠 있음. **문제 피처** 열은 아래 |
| `notifications.csv` | 사람에게 처음 간 진단 경보 (펌프별 운영일 첫 알림, show=True) |
| `cycles/YYYY-MM-DD.csv.gz` | 사이클 판정 전부. `mode`(자동 운전/판정 범위 밖/수집 간격/점검·수동/알람/유량 없음), `score`, `level`, `pump_level`, `notify`, `zn_*`(피처 편차), `raw_*`(원값) |
| `cycle_modes_by_pump.csv` | 펌프별 판정 모드 사이클 수 |
| `summary.md` | 요약 |
| `run_log.txt`, `parts/*/run_log.txt` | 실행 로그 (일별 진행) |

문제 피처 기록 (진단이 사유를 정할 때 본 값 그대로 — `PumpDiagnoser.state`)
- `warnings.jsonl` 각 경고 이벤트에 `diag_code`(진단 규칙), `zn_med`(최근 10사이클 창의 피처별 편차 중앙값, ±1 = 정상 한계),
  `evidence`(규칙별 증거)를 붙인다. 운영 로그의 `top`(마지막 한 사이클의 편차 상위 3개)과는 다른 값이다.
- `warning_episodes.csv`
  - `feature_first` / `feature_first_ko`: 경고가 뜬 순간 가장 크게 벗어난 피처와 방향 (예: `압력/기대 높음 (+2.47)`)
  - `features_first_over05`: 그 순간 |편차| 0.5 이상인 피처 전부 (진단 판정 최소 증거 0.5)
  - `zn_<피처>` 8열: 그 순간 피처별 편차, `evidence_first`: 첫 사유의 증거 값
  - `peak_feature`: 경고가 떠 있는 동안 가장 크게 벗어난 피처와 값
- 피처 8개: pump_resid 펌프 잔차 · r_phys 압력/기대 · t_self 응답 시간 · decel_half_sec 감속 반감 ·
  release_half_sec 압력 해제 반감 · ft_cv 유량 흔들림 · pt_std 압력 흔들림 · P0 시작 전 압력

운영 경고와 같은 정의
- 화면에 뜬 경고 = `PumpMonitor.check` 출력에서 `over=True`인 펌프 (`Pump_Anomaly`). `raised`는 처음 뜬 시각, `cleared`는 내려간 시각.
- `updated`는 `mse·level·cycle_level·active·reason·message·type·device·hold_until` 중 하나가 바뀔 때 남긴다.
  운영 로그의 `updated` 기록 간격과는 다를 수 있으니 비교는 `raised`/`cleared`(또는 `warning_episodes.csv`)로 한다.

주의: 학습 구간(09-10 ~ 10-03)이 기간에 들어 있다. 그 구간은 성능이 실제보다 좋게 나올 수 있으니 나눠서 본다.
