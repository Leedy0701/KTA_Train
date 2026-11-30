# 진경고 결과

- 입력: `../model_review_1103/warning/predictive_warnings`
- 기간: 2026-10-15 00:00 ~ 2026-11-16 00:00 (KST, 일 32개)
- 일: KST 하루(00~24시). 가동 일만 셈 (사이클 100개 이상, `operating_days.csv`). 기간 중 비가동 일 6개: 10-18, 10-25, 11-01, 11-07, 11-08, 11-15
- 경고 단위: 펌프
- 규칙: 3일 연속 울리면 발생, 2일 연속 안 울리면 그 다음 일 시작 시각에 해제

## 핵심 지표: 켜져 있던 일 (펌프-일)

건수는 진경고를 몇 조각으로 나눴는지에 따라 달라진다. 거르는 정도는 켜져 있던 일로 비교한다.
한 펌프에 사유가 여럿 켜져 있어도 그 펌프의 그 일은 하나로 센다.

- 가동 펌프-일: 364
- 원래 경고가 울린 펌프-일: 278 (76%)
- 진경고가 켜진 펌프-일: 238 (65%)
- 건수: 원래 경고 185건 → 진경고 15건 (기간 끝까지 진행 중 12건)

## 펌프별

| pump | 가동 일 | 원래 경고 울린 일 | 진경고 켜진 일 | 원래 경고 건수 | 진경고 건수 |
|---|---|---|---|---|---|
| I1 | 26 | 25 (96%) | 23 (88%) | 20 | 1 |
| I2 | 26 | 26 (100%) | 24 (92%) | 12 | 1 |
| I3 | 26 | 8 (31%) | 9 (35%) | 7 | 1 |
| I4 | 26 | 15 (58%) | 8 (31%) | 14 | 2 |
| I5 | 26 | 22 (85%) | 19 (73%) | 18 | 1 |
| I6 | 26 | 26 (100%) | 24 (92%) | 22 | 1 |
| I7 | 26 | 26 (100%) | 24 (92%) | 4 | 1 |
| P1 | 26 | 10 (38%) | 0 (0%) | 10 | 0 |
| P2 | 26 | 26 (100%) | 24 (92%) | 6 | 1 |
| P3 | 26 | 14 (54%) | 9 (35%) | 14 | 2 |
| P4 | 26 | 20 (77%) | 23 (88%) | 19 | 1 |
| P5 | 26 | 26 (100%) | 24 (92%) | 14 | 1 |
| P6 | 26 | 8 (31%) | 3 (12%) | 8 | 1 |
| P7 | 26 | 26 (100%) | 24 (92%) | 17 | 1 |
| **합계** | 364 | 278 (76%) | 238 (65%) | 185 | 15 |

## 진경고 목록

| id | pump | reason | 연속 시작 일 | 발생 | 해제 | 울린 일 | 안 울린 일 | 원래 경고 수 | 최고 등급 |
|---|---|---|---|---|---|---|---|---|---|
| T0001 | P2 | pump_head_resistance_high;pump_line_resistance_high | 2026-10-15 | 2026-10-17 06:50 | 진행 중 | 27 | 0 | 6 | 주의 |
| T0002 | I7 | pump_head_resistance_high;pump_line_resistance_high;pump_line_resistance_low | 2026-10-15 | 2026-10-17 06:50 | 진행 중 | 28 | 0 | 4 | 주의 |
| T0003 | P7 | pump_head_resistance_high;pump_line_resistance_high;pump_pattern;pump_response_change | 2026-10-15 | 2026-10-17 06:57 | 진행 중 | 26 | 0 | 17 | 주의 |
| T0004 | I2 | pump_head_resistance_high;pump_line_resistance_high | 2026-10-15 | 2026-10-17 07:23 | 진행 중 | 26 | 0 | 12 | 주의 |
| T0005 | P5 | pump_line_resistance_low;pump_pattern;pump_response_change | 2026-10-15 | 2026-10-17 07:26 | 진행 중 | 26 | 0 | 14 | 주의 |
| T0006 | I6 | pump_head_resistance_low;pump_line_resistance_high;pump_line_resistance_low;pump_pattern | 2026-10-15 | 2026-10-17 10:38 | 진행 중 | 27 | 0 | 22 | 주의 |
| T0007 | P4 | pump_flow_fluctuation;pump_flow_reading_high;pump_line_resistance_high;pump_pattern | 2026-10-16 | 2026-10-19 07:14 | 진행 중 | 20 | 5 | 19 | 주의 |
| T0008 | I1 | pump_flowmeter_low;pump_line_resistance_high;pump_line_resistance_low;pump_pattern;pump_pump_output_low | 2026-10-16 | 2026-10-19 09:39 | 진행 중 | 25 | 0 | 20 | 주의 |
| T0009 | I3 | pump_flow_reading_high;pump_pattern | 2026-10-20 | 2026-10-22 06:52 | 2026-11-01 00:00 | 6 | 5 | 5 | 주의 |
| T0010 | I5 | pump_line_resistance_high;pump_line_resistance_low;pump_pattern;pump_response_change | 2026-10-21 | 2026-10-23 07:14 | 진행 중 | 20 | 1 | 16 | 주의 |
| T0011 | I4 | pump_pattern | 2026-10-26 | 2026-10-28 11:49 | 2026-10-31 00:00 | 3 | 2 | 3 | 주의 |
| T0012 | P3 | pump_pattern;pump_response_change | 2026-10-27 | 2026-10-29 07:47 | 2026-11-04 00:00 | 4 | 3 | 4 | 주의 |
| T0013 | I4 | pump_line_resistance_low;pump_pattern | 2026-11-06 | 2026-11-10 10:21 | 진행 중 | 7 | 0 | 7 | 주의 |
| T0014 | P3 | pump_pattern | 2026-11-09 | 2026-11-11 14:07 | 진행 중 | 4 | 2 | 4 | 주의 |
| T0015 | P6 | pump_head_resistance_low;pump_line_resistance_high | 2026-11-10 | 2026-11-12 09:09 | 진행 중 | 5 | 0 | 5 | 알림 |
