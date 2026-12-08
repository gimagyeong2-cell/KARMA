# KARMA

Kalman-Anchored Residual Masked Adaptation for Sports Multi-Object Tracking

## 프로젝트 상태
- DiffMOT 환경 재현 및 baseline 추적 평가 완료 (팀원 보고 기준).
- GT 트랙별 detection gap 및 구간별 ID 유지율 분석 완료.
- 이 저장소에는 아직 재현된 DiffMOT 소스 및 실행 노트북이 반입되지 않았습니다.

## 목표
Kalman 기반 예측에 DiffMOT 잔차 보정을 적용하고, masked training, mask-aware input, gap-weighted re-entry loss를 평가한다.

## 협업
- A: Kalman, loss, evaluation
- B: masked dataset, fine-tuning, mask-aware input
- C: residual model, tracker integration
- main: 검증된 코드 / develop: 통합 테스트 / feature/*: 개인 작업

[실험 계획](docs/experiment-plan.md) | [협업 규칙](docs/workflow.md)

## 데이터 및 환경
SportsMOT train/validation, 공식 YOLOX detections, ReID embeddings 및 DiffMOT checkpoint는 Git에 포함하지 않는다. 대용량 데이터는 Colab 로컬, 체크포인트와 결과는 용량이 허용되는 Drive에 보관한다.

Upstream: https://github.com/ShuCvlab/DiffMOT — 소스 반입 시 원본 라이선스와 저작권 표시를 보존한다.
