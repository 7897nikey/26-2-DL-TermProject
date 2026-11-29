# 실행 스크립트 (본 학습·튜닝)

모두 **저장소 루트에서** 실행한다. 학습 함수와 평가 함수는 `src/train`, `src/eval`의 것을 그대로 불러 쓰므로,
결과 형식(`results/eval/{모델}/{조건}/fold{k}_seed{s}_test.tsv` + `.meta.json`)이 모델과 상관없이 같다.

| 파일 | 하는 일 | conda 환경 |
|---|---|---|
| `run_main.py` | DistMult 본 학습 (fold × seed) + test 평가. `train.py`와 같은 절차·공통 설정 | hetkg |
| `run_transe.py` | TransE 본 학습 (LibKGE, 원논문 하이퍼파라미터) + `batch.py`로 test 평가. 순정 LibKGE라 조건 A·B만 가능 | libkge (`env/setup_libkge.sh`) |
| `run_rgcn_main.py` | R-GCN + DistMult 디코더 본 학습 + test 평가. `train2.py`와 같은 절차, R-GCN 공통 설정 | hetkg |
| `tune_b.py` | DistMult 튜닝 (B fold 1, valid E1) | hetkg |
| `tune_rgcn.py` | R-GCN 튜닝 (B fold 1, valid E1). epoch당 시간도 기록 | hetkg |

## 공통 설정 (모든 조건 공통, B fold 1 튜닝 → `results/tuning/README.md`)

| 모델 | 설정 |
|---|---|
| DistMult | Adagrad lr 0.8, dim 128, entity·relation dropout 0.35, batch 128 |
| TransE | 원논문 No Gene 최적값 그대로 (Adagrad lr 0.0197, dim 256, batch 256, loss kl 등) |
| R-GCN | AdamW lr 0.001, weight decay 0 (팀 코드 기본값, 탐색 안 함), dim 128, entity·relation dropout 0.1, layers 2, bases 30, encoder dropout 0.2, edge dropout 0.5, batch 4096 |
| 모두 | 2 epoch마다 valid E1, patience 10, 최대 200 epoch, 음성 head 3 / tail 110 |

## 사용 예 (cscloud, GPU)

```
cd ~/workspace/26-2-DL-TermProject
jobsubmit -p a5000 -c 3 -m 20G -G 1 -t 0-00:30:00 bash scripts/run.sh hetkg scripts/run_main.py --condition A --folds 1 --seeds 0 --max-epochs 4   # 점검
jobsubmit -p a5000 -c 3 -m 20G -G 1 -t 1-00:00:00 bash scripts/run.sh hetkg scripts/run_main.py --condition A                                     # 본 학습 15번
jobsubmit -p a5000 -c 3 -m 20G -G 1 -t 1-00:00:00 bash scripts/run.sh libkge scripts/run_transe.py --condition A                                  # TransE
```

`scripts/run.sh`는 conda 환경을 켜고 저장소 루트로 이동해 파이썬 스크립트를 실행한다(첫 인자 = conda 환경 이름).

- `--folds 1 2 3`처럼 나눠 job 두 개로 돌리면 빨라진다.
- 끝난 (fold, seed)는 건너뛰므로, 시간 초과로 끊겨도 같은 명령을 다시 제출하면 이어서 한다.
- `--max-epochs`를 바꾸면 점검 모드라 결과가 `results/eval_smoke/`에 따로 저장된다.

## 주의

- **R-GCN은 무겁다.** 배치마다 그래프 전체를 인코딩한다. B는 1 epoch 약 10초지만, A·C는 그래프가 약 15배라 훨씬 느리다. 본 학습 전에 2 epoch만 돌려 속도를 확인하고, 1일(클러스터 한도) 안에 끝나는지 계산할 것.
- **R-GCN은 같은 seed여도 결과가 소폭 다르다.** GPU의 이웃 합산 연산이 비결정적이라서다 (B fold 1 seed 0 valid E1: 튜닝 0.2094, 본 학습 0.2029).
- **TransE C·D·A′**는 LibKGE에 커스텀 샘플러가 필요하다 (`src/eval/README.md` 2.5절).
- GPU 노드에 git이 없어 meta의 `git_commit`이 `unknown`으로 남는다. 실행한 코드 버전은 따로 적어 둘 것.
