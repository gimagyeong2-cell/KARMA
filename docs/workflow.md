# 협업 규칙

- `main`: 검증된 공통 코드; `develop`: 통합 테스트.
- `feature/kalman-loss` (A), `feature/masked-training` (B), `feature/residual-model` (C).
- 재현된 실제 Baseline을 먼저 반입하고 세 feature 브랜치에 동기화한다. 현재 초기 문서만 있는 브랜치에서 모델을 구현하지 않는다.
- A: Kalman, weighted GIoU loss, 평가. B: masked dataset, mask-aware input, fine-tuning. C: residual model, checkpoint compatibility, tracker integration.
- 먼저 좌표 표현, 정규화, history shape, mask/gap 규격, 학습/추론 인터페이스 합의. 미래 GT는 입력 금지.
- 기능별 테스트 후 develop으로 PR, 팀원 리뷰 및 smoke test 후 main 통합. 같은 파일을 동시에 수정하지 않도록 협의.
- 대용량 파일/토큰/개인정보 업로드 금지. 실제 환경과 결과의 경로 및 commit SHA를 기록한다.
- 12/10 첫 통합, 12/12 핵심 모델 결과, 12/14 발표용 결과 확정, 12/16 발표, 12/20 제출 (2026년 목표 일정).
