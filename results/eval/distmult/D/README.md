# DistMult 조건 D 실험 결과

- 실행별 요약은 results/main_distmult_D.tsv에 팀 공통 열 형식으로 기록했다. 기록이 없는 last_epoch, early_stopped, seconds는 추정하지 않고 NA로 표시했다.

## 실행 정보

- 조건: D (유전자 제거 그래프 + 타입 제한 음성 샘플링)
- fold: 1~5, seed: 0·1·2, 총 15회
- 학교 클러스터 Job: 1528. 사용자 확인 출력: COMPLETED, ExitCode 0:0, 소요시간 03:40:04
- Conda 환경: dltp. 사전 환경 확인 당시 Python 3.11.18, PyTorch 2.6.0+cu126, NumPy 2.4.6
- GPU 제출 옵션: a5000, GPU 1개, CPU 3개, 메모리 20G
- 실행 코드: [train_distmult_D.py](../../../../src/train/train_distmult_D.py), [trainer.py](../../../../src/train/trainer.py), [distmult.py](../../../../src/train/distmult.py), [negative_sampling.py](../../../../src/train/negative_sampling.py)
- 실행 당시 파일명은 train.py였다. 공용 코드에 영향을 주지 않도록 실행 내용을 그대로 train_distmult_D.py로 분리했고, 공용 train.py는 기준 ff9d2fa 버전을 유지한다.
- 코드 기준: ff9d2fa 위에 이 브랜치의 학습 실행 인자·시험 결과 저장·smoke 옵션 변경을 적용한 상태로 실행했다.
- 실행 당시 Git 정보는 결과 JSON에 git_commit=unknown, git_dirty=null로 기록됐다. 원본 JSON은 변경하지 않았다. 이 결과를 추가하는 커밋은 실행 코드의 사후 보존용이며 실행 당시 커밋으로 소급 해석하지 않는다.

## 공통 설정

| 항목 | 값 |
|---|---|
| Optimizer / learning rate | Adagrad / 0.8 |
| Batch size / embedding dimension | 128 / 128 |
| Entity / relation dropout | 0.35 / 0.35 |
| 최대 epoch / patience / 검증 주기 | 200 / 10 / 2 epoch |
| 학습 역관계 | 명시적으로 추가 (관계 수 46) |
| 음성 개수 | head 3 / tail 110 |
| 학습 중 양성 필터링 | 사용하지 않음 |
| 모델 선택 | valid E1 micro MRR 최고 checkpoint |
| 시험 평가 | 최고 모델 재로딩 후 E1/E2/E3, 질병→약물 |

## 파일과 점검 결과

- `fold{k}_seed{s}_test.tsv`: 질의별 순위와 reciprocal rank (15개).
- `fold{k}_seed{s}_test.meta.json`: 평가 요약·설정·최고 epoch 등 (15개).
- Checkpoint 15개는 서버의 `checkpoints/distmult/D/`에 보관한다(약 690MB, 일반 Git 업로드 제외).
- Smoke 결과는 포함하지 않는다. 본 결과는 모두 smoke_test=false이며 각 fold의 전체 학습 triple과 역관계를 사용했다.
- 2026-11-28 점검: 15조합 완비, checkpoint 존재, 설정 일치, manifest 해시 일치, TSV/JSON 평가 건수와 micro MRR 일치, 유한 순위·RR, 중복 질의 없음.
- E1/E2 질의 수: fold 순서로 151, 149, 150, 150, 151. E3는 fold마다 151.
- 15회 E1 micro MRR의 단순 평균: 0.2132738906. fold별 질의 수가 달라 이 값은 질의 수 가중 out-of-fold 지표와 구분한다.
- 최고 checkpoint epoch 범위: 18~60.
- A/B/C가 없으므로 이 결과만으로 ΔU·ΔT·I 또는 가설 판정을 계산하지 않는다.

## 재실행 예시

저장소 루트에서 GPU Job 내부에 실행한다. 기존 결과가 있는 경우 기본적으로 중단한다.

```bash
conda run --no-capture-output -n dltp python -u src/train/train_distmult_D.py \
  --condition D --fold 1 --seed 0 --device cuda
```

코드와 결과 정리·검토에 Codex 지원을 받았다.
