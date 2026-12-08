# KARMA 실험 계획

## 연구 질문
- RQ1: detection gap 길이에 따라 원본 DiffMOT의 ID 유지 성능이 어떻게 변하는가?
- RQ2: masked fine-tuning과 Kalman residual이 재등장 위치 예측을 개선하는가?
- RQ3: mask-aware input 및 gap-weighted loss가 추가 효과를 제공하는가?
- RQ4: 실제 tracking 성능으로 개선이 이어지는가?

## 실험
| ID | 실험 | 담당 | 상태 |
|---|---|---|---|
| E0 | Baseline 재현 및 1–5/6–15/16+ detection gap 분석 | A | 완료(팀 보고) |
| E1 | Kalman vs DiffMOT 단독 motion prediction | A | 예정 |
| E2 | 일반 fine-tuning vs masked training | B | 예정 |
| E3 | Kalman-anchored residual | C | 예정 |
| E4 | Mask-aware input | B/C | 예정 |
| E5 | Gap-weighted re-entry GIoU loss | A/B/C | 예정 |
| E6 | 전체 tracker 평가 | 공동 | 예정 |

## Ablation
A0 Kalman; A1 Original DiffMOT; A2 DiffMOT-FT; A3 DiffMOT-Masked; A4 Residual DiffMOT; A5 KARMA-Masked; A6 KARMA-MaskAware; A7 KARMA-IoU; A8 KARMA-Full. 최소 목표 A0/A1/A2/A3/A5. 먼저 단독 모션 평가 후 주요 모델만 tracker 통합.

## 평가 규격
SportsMOT train 학습, 미리 고정한 validation 평가. 공통 YOLOX/ReID/association/track buffer 및 GT 기반 gap 이벤트 목록. 재등장 예측은 재등장 detection을 사용하기 전 측정. 마지막 관측 t, 누락 g, 재등장 t+g+1. 평가 gap 1,3,5,10,15,20,30; 학습 gap 1–15. Re-entry IoU, center error, IoU>=0.5 비율; HOTA, IDF1, AssA, MOTA, IDSW 및 gap별 ID 유지율. 재등장 ID 미할당도 기록. 실제 가림과 detection gap은 구분. GT 누출 금지.

## 초기 설정(미검증 제안)
pretrained SportsMOT epoch1200, LR 1e-5, batch 64, 5 epochs, mask probability 0.5, seed 123. Smoke test 후 조정. 동일한 비교군은 학습 예산 통제. Residual은 동일 좌표계에서 GT-Kalman으로 학습. 추가 loss = lambda*(1+alpha*min(g,15)/15)*(1-GIoU), alpha=1, lambda=0.5 초기 제안. Gradient 검증 필수.

## 일정
12/8 인터페이스 및 smoke test; 12/9–10 병렬 구현; 12/10 1차 통합; 12/11–12 핵심 모델 학습 및 평가; 12/13–14 전체 평가 및 ablation; 12/15 발표 준비; 12/16 발표; 12/17–19 추가 실험 및 보고서; 12/20 제출. 실제 학습 시간에 따라 P1 기능(마스크 입력 및 추가 loss)은 조정.
