# 하이퍼파라미터 튜닝 기록 (조건 B, fold 1, valid E1 micro MRR)

test는 보지 않았다. 고른 설정은 모든 조건(A, A′, B, C, D)에 그대로 쓴다.

## DistMult (`scripts/tune_b.py`)

| 파일 | 내용 | 결론 |
|---|---|---|
| `results_B_dim128.tsv`, `results_B_dim256.tsv` | 1차: lr {0.1, 0.25, 0.464, 0.8} × dropout {0, 0.2, 0.35} × dim {128, 256}, seed 0, patience 3 | dropout 필수(0이면 ≤ 0.11), dim 128 ≥ 256, lr 0.1은 너무 느림. 단 patience 3이 28~46 epoch에서 학습을 끊어 순위가 왜곡됨 |
| `round2_seed{0,1,2}.tsv` | 2차: lr {0.25, 0.464, 0.8} × dropout {0.2, 0.35}, dim 128, 150 epoch 멈추지 않고, seed 3개 | **lr 0.8 / dropout 0.35** 평균 0.226으로 1위 (seed별 0.21~0.24). patience 시뮬레이션으로 patience 10, 최대 200 epoch 근거 확보 |
| `check_A.tsv`, `check_A_lr08.tsv` | 조건 A에서 lr 0.25 vs 0.8 (patience 10) | lr 0.8 → 0.172, lr 0.25 → 0.116. 공통 설정 확정 |

## R-GCN + DistMult 디코더 (`scripts/tune_rgcn.py`)

| 파일 | 내용 | 결론 |
|---|---|---|
| `rgcn_speed.tsv` | batch 128, 2 epoch (당시 서버 R-GCN 코드가 옛 버전이라 검증에서 실패) | 2 epoch에 458초 → 1 epoch 약 3.5~4분. 튜닝 불가 |
| `rgcn_speed_b4096.tsv` | batch 4096, 4 epoch | 1 epoch 9.7초, 검증 정상 → **batch 4096** |
| `rgcn_round1_seed{0,1,2}.tsv` | lr {0.001, 0.003, 0.01} × dropout {0.0, 0.05, 0.1, 0.2, 0.35} 중 일부, seed 2~3개 | **lr 0.001 / dropout 0.1** seed 3개 모두 1위 (평균 0.224). dropout은 0.1에서 정점 (0.0: 0.181, 0.05: 0.175, 0.2: 0.185~0.194, 0.35: 0.094). lr은 0.001보다 낮추면 200 epoch 안에 수렴하지 못할 위험이 있어 하한으로 둠 |

weight decay(0)와 인코더 설정(layers 2, bases 30, encoder dropout 0.2, edge dropout 0.5)은 팀 코드 기본값이며 탐색하지 않았다.

## TransE

튜닝하지 않았다. 원논문 No Gene 최적 설정(`configs/replication/hetionet-fold1-nogene-with-inverse-transe.yaml`)을 쓰고, 검증 기준(valid E1)과 early stopping(patience 10, 최대 200 epoch)만 공통 규칙에 맞췄다.
