# R-GCN + DistMult 조건 D 결과

- 팀 공통 폴더 구조에 맞춰 rgcn_distmult/D에서 rgcn/D로 이동했다. TSV의 model과 JSON의 model_name만 rgcn으로 통일하고 원래 식별자는 JSON original_model_name에 보존했다. 순위·지표·하이퍼파라미터는 변경하지 않았다.
- 실행별 요약: results/main_rgcn_D.tsv. 기록이 없는 last_epoch, early_stopped, seconds는 추정하지 않고 NA로 표시했다.

- 조건 D: 유전자 제거 + 타입 제한 음성 샘플링.
- fold 1~5 × seed 0, 1, 2 = 15회. smoke 결과는 제외한다.
- 실행 파일: [train_rgcn_D.py](../../../../src/train/train_rgcn_D.py).
- 모델: [rgcn_D_model.py](../../../../src/train/rgcn_D_model.py). 평가 인터페이스를 포함한다.
- 학습 루프: [trainer2.py](../../../../src/train/trainer2.py).
- 실행 당시 파일명은 train2.py와 RGCN_distmult.py였다. 실행 후 내용을 전용 파일로 분리하고 import만 새 모델 파일을 가리키도록 변경했다. 공용 원본 파일은 유지한다.

## 설정

팀에서 전달한 B fold 1 valid E1 기준 공통 튜닝값을 적용했다.

| 항목 | 값 |
|---|---|
| Batch / dimension | 4096 / 128 |
| Optimizer / learning rate / weight decay | AdamW / 0.001 / 0.0 |
| Entity / relation dropout | 0.1 / 0.1 |
| Layers / bases | 2 / 30 |
| Encoder / edge dropout | 0.2 / 0.5 |
| 최대 epoch / patience / 검증 주기 | 200 / 10 / 2 epoch |
| 학습 음성 개수 | head 3 / tail 110 |
| 역관계 / 학습 음성 필터링 | 명시적 역관계 포함 / 필터링 없음 |

weight decay 0.0은 실제 실행값이다. 팀 메시지에 해당 값은 명시되지 않았으므로 팀 설정과 일치 여부는 별도 확인이 필요하다.

## 결과 보존 및 검사

- 시험 결과 TSV 15개와 메타데이터 JSON 15개를 원본 그대로 보존한다.
- 검증 E1 micro MRR 최고 checkpoint를 재로딩하여 시험 평가했다.
- 15개 조합의 메타데이터 식별자, checkpoint 존재, 공통 설정 일치, 유한 순위·RR 및 중복 질의 없음, TSV/JSON의 평가 건수·micro MRR 일치를 확인했다.
- 15회 E1 micro MRR의 단순 평균: 0.2078755713. fold별 질의 수가 달라 질의 수 가중 out-of-fold 지표와는 구분한다.
- 최고 epoch 범위: 30~128.
- JSON의 git_commit=unknown은 변경하지 않았다. 이 업로드는 실행 코드의 사후 보존이며 실행 당시 커밋을 증명하는 기록은 아니다.
- Checkpoint는 서버 checkpoints/RGCN_distmult/D/에 보관하고 일반 Git에 넣지 않는다.
- A/B/C 결과 없이 D만으로 가설이나 상호작용 효과를 판정하지 않는다.

## 재실행

저장소 루트의 GPU Job 내부에서 실행한다. 기존 결과는 기본적으로 덮어쓰지 않는다.

```bash
conda run --no-capture-output -n dltp python -u src/train/train_rgcn_D.py \
  --condition D --fold 1 --seed 0 --device cuda
```

코드 작성·평가 연결·결과 검사에 Codex 지원을 받았다.
