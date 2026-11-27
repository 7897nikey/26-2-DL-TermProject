# 평가 코드 (`src/eval/`)

질병→약 순위 평가, LibKGE 학습 중 검증, 일괄 평가, 조건별 집계·통계를 담당한다.
평가 규칙의 기준 문서는 `docs/data_prep_plan.md` 7절이다.

## 목차

1. [한눈에 보기](#1-한눈에-보기)
2. [실험 돌리는 법 (LibKGE)](#2-실험-돌리는-법-libkge)
3. [평가·집계 돌리는 법](#3-평가집계-돌리는-법)
4. [팀 PyTorch 모델을 쓰는 경우](#4-팀-pytorch-모델을-쓰는-경우)
5. [평가 규칙 요약](#5-평가-규칙-요약)
6. [결과 해석 시 주의](#6-결과-해석-시-주의)
7. [환경과 테스트](#7-환경과-테스트)
8. [계획서에 아직 기록되지 않은 평가 결정](#8-계획서에-아직-기록되지-않은-평가-결정)

모든 명령은 저장소 루트에서 실행한다. 경로의 `/절대경로/26-2-DL-TermProject`는 각자 저장소 위치로 바꾼다.

---

## 1. 한눈에 보기

평가가 하는 일:

- 시험(또는 검증) CtD 쌍마다 질병 하나를 질의로, 후보 약물 전체의 점수를 매겨 정답 약물의 순위를 기록한다.
- E1(주 평가)·E2·E3 세 설정으로 질의 1개당 한 줄씩 남긴다.
- 조건(A, B, C, D, A′)·fold·seed 결과를 모아 ΔU, ΔT, I, A′ 분해, 질병 단위 bootstrap, seed 변동, 판정을 낸다.

| 파일 | 역할 |
|---|---|
| `ranking.py` | 기준 구현 (다른 팀원 작성, 수정하지 않음). 과제 읽기, E1/E2/E3, 필터, 동점 |
| `records.py` | 질의별 기록 엔진. 기록 TSV 저장·읽기, setting별 요약 (micro/macro MRR, hits, mean rank) |
| `adapter.py` | 모델 → 점수 함수. 모델 규약, 점수 방향, 고립 개체 0 벡터, `EmbeddingDistMult` 래퍼 |
| `run_eval.py` | `evaluate_model`(결과 파일 + meta.json), `validate`(학습 중 검증), `select_checkpoint` |
| `libkge_adapter.py` | LibKGE 체크포인트 래퍼, 학습 그래프·샘플링 대조, `evaluate_checkpoint` |
| `libkge_job.py` + `libkge/plan_valid.yaml` | LibKGE 학습 중 검증을 계획서 기준(E1 micro MRR)으로 바꾸는 job |
| `libkge_dataset.py` | `splits/` → LibKGE 데이터셋 폴더 (조건·fold 하나) |
| `batch.py` | 실행 목록(runs.tsv)의 체크포인트를 일괄 시험 평가 |
| `aggregate.py` | 조건별 집계·통계·판정 보고서 (markdown + JSON) |
| `tests/` | 테스트 (`_libkge_data.py`는 테스트 도우미) |

데이터 흐름:

```
splits/ ──libkge_dataset.py──▶ LibKGE 데이터셋 ──kge start (+ libkge_job: 2 epoch마다 valid E1)──▶ 체크포인트
                                                                                                    │
runs.tsv (체크포인트, model, 조건, fold, seed) ──batch.py──▶ results/eval/{model}/{조건}/fold{k}_seed{s}_test.tsv (+ .meta.json)
                                                                                                    │
                                                                 aggregate.py ──▶ 보고서 .md / .json
```

---

## 2. 실험 돌리는 법 (LibKGE)

### 2.1 데이터셋 만들기

```bash
conda activate libkge
python src/eval/libkge_dataset.py --splits-dir splits --fold 1 --condition A --out data/libkge/fold1-A
```

- train은 그 조건의 학습 그래프 전부다. 개체 목록은 그 그래프에 연결된 노드만 넣는다. 순정 uniform은 데이터셋의 모든 개체에서 오답을 뽑기 때문이다.
- 조건 B·D(remove)에서는 유전자 제거로 고립된 약물이 낀 valid/test 쌍이 LibKGE의 `valid.del`/`test.del`에서 빠진다(fold 1 valid 2쌍). 우리 평가는 LibKGE의 split이 아니라 `splits/`를 직접 쓰므로 결과에는 영향이 없다.
- 기본은 역관계 트리플을 `<관계 이름>_inv` 관계로 데이터에 넣는 **X형**이다(계획서 5절, 원논문 `*-with-inverse`와 같은 방식). 설정에는 일반 모델(`model: distmult` 등)을 쓴다.
  - X형에서는 정방향 (c, CtD, d)와 역방향 (d, CtD_inv, c) 트리플 모두에 head 3 / tail 110 음성이 붙는다. 그래서 약물 대체 음성 110개가 CtD_inv에서 학습된다. 주 평가 점수 score(d, CtD_inv, c)의 근거가 이것이다(8절 1번).
- `--reciprocal`을 주면 역관계 없는 **R형**을 만든다(`model: reciprocal_relations_model`용). **계획서 밖이다.**
  - LibKGE R형은 s 자리 오염을 score(o, r_inv, s′)로 계산한다. 그래서 CtD_inv가 보는 약물 대체 음성은 `num_samples.s`(3)개뿐이고, 질병 대체 음성은 없다.
  - 평가와 학습 중 검증은 이 설정을 에러로 막는다(2.4). 빠른 테스트에만 `user.allow_nonplan_sampling: true`와 함께 쓴다.

### 2.2 설정 파일

학습 설정(예: `my_fold1_A_seed0.yaml`)의 예다. **`# 계획서 검증`부터 아래는 그대로 넣는다.**

```yaml
job.type: train
job.device: cpu                      # 서버 GPU면 cuda
dataset.name: /절대경로/26-2-DL-TermProject/data/libkge/fold1-A   # 절대경로
model: distmult                      # X형 데이터(기본) + 일반 모델. reciprocal_relations_model은 계획서 밖
random_seed: {default: 0, python: 0, torch: 0, numpy: 0}           # seed마다 바꾼다
train:
  type: negative_sampling
  max_epochs: 200                    # 계획서 3절 최대 에폭
  batch_size: 256
  optimizer: {default: {type: Adagrad, args: {lr: 0.02}}}
negative_sampling:
  sampling_type: uniform
  num_samples: {s: 3, p: 0, o: 110}  # 계획서 6절. 빠뜨리면 LibKGE 기본값(o = s = 3)이 되어 에러로 막힌다
lookup_embedder: {dim: 256}

# 계획서 검증 (src/eval/libkge/plan_valid.yaml 맨 위 주석과 같다)
modules: [libkge_job]
import: [libkge/plan_valid]          # 모델 yaml과 함께 쓰면 예: import: [distmult, libkge/plan_valid]
eval.type: plan_e1_valid
valid.split: valid
valid.metric: e1_mrr_micro_valid
valid.metric_max: true
valid.every: 2
valid.last: false
valid.early_stopping.patience: 10
valid.early_stopping.threshold.metric_value: 0.0
train.checkpoint.every: 2
train.checkpoint.keep: 0             # select_checkpoint로 사후 검산하려면 0(전부 보관), 디스크가 부족하면 3
user:
  splits_dir: /절대경로/26-2-DL-TermProject/splits
  fold: 1
  condition: A                       # A, A_prime, B, C, D
```

하이퍼파라미터 값(`max_epochs`, `lr`, `dim` 등)은 예시일 뿐이다. `num_samples`는 예시가 아니라 계획서 값이다.

### 2.3 학습

```bash
conda activate libkge
PYTHONPATH=$PWD/src/eval kge start my_fold1_A_seed0.yaml --folder checkpoints/distmult/fold1-A-seed0
```

- `PYTHONPATH`가 `src/eval`을 가리켜야 LibKGE가 `libkge_job` 모듈과 `libkge/plan_valid.yaml`을 찾는다. LibKGE 소스는 고치지 않는다.
- trace에는 2 에폭마다 `e1_mrr_micro_valid`(주 지표), `e1_mrr_macro_valid`, `e2_mrr_micro_valid`, `e3_mrr_micro_valid`가 남는다.
- 최고 체크포인트는 `checkpoint_best.pt`다. 이 값은 같은 체크포인트를 `run_eval.validate`로 따로 계산한 값과 같다(테스트로 확인).
- trace에는 LibKGE 데이터 폴더 번호표(`entity_ids.del`, `relation_ids.del`)의 sha256도 남는다.
  - 이 값은 체크포인트의 `valid_trace`에 저장된다.
  - 평가할 때 지금 데이터 폴더(또는 `dataset_dir`)의 파일과 대조한다. 번호 순서가 다른 폴더면 임베딩이 다른 개체에 붙으므로 에러를 낸다.
  - 기록이 없는 체크포인트(첫 검증 전, libkge_job 없이 학습)는 meta.json에 `"id_map_verified": false`가 남고, 집계 보고서에 경고로 나온다.

### 2.4 job이 막는 것

| 언제 | 무엇 | 메시지 핵심 |
|---|---|---|
| 학습 시작 전 | `eval.type`, `valid.*`가 위 설정과 다름 | "계획서 3절 검증 설정과 다르다" + 넣을 줄 |
| 학습 시작 전 | `valid.last: true` (`max_epochs`와 상관없이) | "계획서 3절 검증 설정과 다르다" |
| 학습 시작 전 | `train.type`이 `negative_sampling`이 아님 (KvsAll, 1vsAll) | "train.type: negative_sampling 필요" |
| 학습 시작 전 | 학습 중 음성 필터링(`negative_sampling.filtering.*: true`) | "계획서 6절". `user.allow_negative_filtering: true`면 경고만 |
| 학습 시작 전 | `model: reciprocal_relations_model`(R형) 또는 `num_samples`가 s 3 / p 0 / o 110이 아님 | "음성 샘플링 설정이 계획서와 다르다". `user.allow_nonplan_sampling: true`면 넘어감 |
| 학습 시작 전 | `user.splits_dir`·`fold`·`condition` 없음 | user 블록 안내 |
| 첫 검증(2 에폭) | 학습 데이터 ≠ 그 조건·fold의 `train.tsv`, valid/test CtD가 학습에 섞임, LibKGE valid에 test 쌍 | "학습 그래프와 맞지 않는다" |
| 첫 검증 | 순정 uniform인데 데이터셋 개체 ≠ `neg_pool_U.txt` | "고립 노드나 다른 그래프 노드가 오답으로 뽑혔다" |
| 첫 검증 | 역관계 방식이 X형이 아님(R형, 역관계 없음) 또는 `num_samples`가 계획서와 다름 | "음성 샘플링 설정이 계획서와 다르다". `user.allow_nonplan_sampling: true`면 경고 + `sampling_verified: false` |
| 첫 검증 | 순정 uniform인데 조건이 A′·C·D | "커스텀 샘플러 필요" |

`user.allow_nonplan_sampling: true`는 빠른 테스트처럼 일부러 계획서 밖 설정을 쓸 때만 넣는다.
- 결과는 평가되지만 meta.json에 `"sampling_verified": false`와 이유(`sampling_check.nonplan_sampling`)가 남는다.
- 집계 보고서 맨 위에 경고가 나온다.
- 시험 평가(`evaluate_checkpoint`, `batch.py`)도 같은 검사를 한다.

### 2.5 조건별 가능 여부

| 조건 | 순정 LibKGE (`sampling_type: uniform`) | 비고 |
|---|---|---|
| A | 가능 | 데이터셋 개체 = keep 연결 노드 |
| B | 가능 | 데이터셋 개체 = remove 연결 노드 |
| A′ | 불가 | 그래프는 keep, 오답 후보는 remove 연결 노드 → 커스텀 샘플러 필요 |
| C, D | 불가 | 같은 유형만 오답 → 커스텀 샘플러 필요 |

커스텀 샘플러 규약은 아직 없다. 커스텀 설정의 체크포인트는 평가는 되지만 meta.json에 `"sampling_verified": false`가 남고, 집계 보고서 맨 위에 경고로 나온다. 커스텀 샘플러여도 역관계 방식(X형)과 `num_samples`(3/0/110) 검사는 똑같이 한다.

---

## 3. 평가·집계 돌리는 법

### 3.1 실행 목록 `runs.tsv`

탭 구분이고 헤더가 필수다. 상대경로는 `runs.tsv`가 있는 폴더를 기준으로 한다. 조건·fold·seed는 적힌 값만 쓴다(폴더 이름에서 추측하지 않는다).

```
checkpoint	model	condition	fold	seed	dataset_dir
checkpoints/distmult/fold1-A-seed0/checkpoint_best.pt	distmult	A	1	0
checkpoints/distmult/fold1-B-seed0/checkpoint_best.pt	distmult	B	1	0
```

- `dataset_dir`는 선택이다. 체크포인트를 다른 곳으로 옮겨서 학습 때의 LibKGE 데이터 폴더 경로가 바뀌었을 때만 적는다.
- 목록 자체에 오류가 있으면(헤더, 빈 값, 모르는 조건, fold 1~5 밖, 같은 (model, condition, fold, seed) 중복) 아무것도 실행하지 않고 종료 코드 2를 낸다.

### 3.2 일괄 평가

```bash
conda activate libkge
python src/eval/batch.py --runs runs.tsv --splits-dir splits --out-dir results/eval
```

- 줄마다 학습 그래프와 샘플링을 대조한 뒤 test를 평가한다.
- 이미 결과가 있고, 그 meta.json의 `checkpoint_sha256`이 목록의 체크포인트 파일과 같을 때만 건너뛴다.
  - 해시가 다르면(재학습 후 `--overwrite`를 잊은 경우) 그 줄을 실패로 보고한다. 체크포인트 파일이 없거나 meta에 해시가 없을 때도 실패다.
  - 옛 결과가 조용히 집계되지 않게 하려는 것이다. 다시 평가하려면 `--overwrite`를 준다.
- 한 줄이 실패해도 끝까지 진행하고, 마지막에 실패 목록(줄 번호, 메시지)을 출력한다. 실패가 있으면 종료 코드 1이다.

### 3.3 집계

```bash
python src/eval/aggregate.py --out-dir results/eval --model distmult --report results/eval/distmult_report.md
python src/eval/aggregate.py --out-dir results/eval --model distmult --report results/eval/distmult_prelim.md --preliminary
```

- 기본 모드에는 A·B·C·D 모두, fold 1~5 모두, 조건 간 같은 seed 집합이 필요하다. 하나라도 없으면 `[집계 오류]` 메시지와 함께 종료 코드 2를 낸다. meta.json이 없거나 읽을 수 없는 결과 파일도 같은 오류다.
- 비교하는 모든 실행(A·B·C·D·A′)의 음성 샘플링 설정 `sampling_signature`가 같아야 한다.
  - 비교 항목은 train.type, 역관계 방식, 실제 num_samples, 학습 중 필터링이다.
  - 다르면 `[집계 오류]`다. `user.allow_nonplan_sampling` 사용 여부와 상관없다.
  - 음성 후보 집합(풀)은 조건마다 원래 다르므로 비교하지 않는다.
  - 일부 실행에만 기록이 있어도 오류다. 모든 실행에 기록이 없으면(팀 PyTorch 학습 등) 경고만 낸다(4절).
- `--preliminary`는 조건이나 fold 일부만으로 집계한다. 계산 가능한 대비만 내고(A·B만 있으면 ΔU만), 판정 칸은 "예비"로 표시한다. 보고서 맨 위에 **"예비 결과 … 최종 판정에 쓰지 않는다"**가 찍힌다.
- 그 밖의 옵션: `--split valid`, `--n-boot 10000`(기본), `--boot-seed 0`(기본), `--splits-dir`, `--json`.

### 3.4 결과 폴더 구조

```
results/eval/
  distmult/
    A/fold1_seed0_test.tsv          # 질의 1개당 한 줄 (E1/E2/E3)
    A/fold1_seed0_test.meta.json    # adapter 정보, 요약, manifest sha256, git, 체크포인트 sha256, 샘플링 대조·sampling_signature, id_map_verified
    B/...
  distmult_report.md / distmult_report.json
```

기록 TSV 열: `model condition fold seed split setting disease_id drug_id rank rr n_rivals n_higher n_ties`
(id는 `splits/entities.tsv`의 정수 번호다.)

---

## 4. 팀 PyTorch 모델을 쓰는 경우

평가가 모델에 요구하는 것(`adapter.py` 맨 위 "모델 담당자 안내"):

| 이름 | 뜻 |
|---|---|
| `model.num_relations` | 역관계 포함 관계 수, 46 (원래 23 + 역관계 23, 역관계 번호 = 원래 + 23) |
| `model.entity_representations()` | `[47031, dim]` 평가용 개체 표현. R-GCN은 그 조건의 학습 그래프(+역관계)로 인코더를 한 번 돌린 결과 |
| `model.score_with(h, rel_id, t)` | `[B, M]` 모든 (h_i, t_j) 점수, 클수록 참 |
| `model.training`, `model.eval()`, `model.train(mode)` | nn.Module과 같은 의미 |

`entity_embedding`/`relation_embedding`만 있는 DistMult(예: `src/train/dummy_model.py`)는 `adapter.EmbeddingDistMult(model)`로 감싸면 된다.

학습 루프에 넣는 예(`run_eval.py` 맨 위 docstring과 같다):

```python
import sys
sys.path.insert(0, "src/eval")
from adapter import EmbeddingDistMult
from run_eval import validate, evaluate_model

best, bad, patience = float("-inf"), 0, 10         # 계획서 3절: 2 epoch마다 검증, patience 10
for epoch in range(1, num_epochs + 1):
    train_one_epoch(...)                            # 역관계 포함 학습 (train_with_inverse, num_relations=46)
    if epoch % 2 == 0:
        score, summary = validate(EmbeddingDistMult(model), "splits", fold, condition)   # 항상 valid
        if score > best:
            best, bad = score, 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            bad += 1
            if bad >= patience:
                break

# 최고 checkpoint를 다시 읽은 뒤 시험 평가는 한 번만
evaluate_model(EmbeddingDistMult(model), "distmult", "splits", fold, condition, seed, "test", "results/eval")
```

- `validate`에는 split 인자가 없다. 튜닝에 test가 섞이지 않게 하려는 것이다.
- 두 함수 모두 모델의 train/eval 모드를 기억했다가 되돌린다.
- 이렇게 만든 결과도 `aggregate.py`로 그대로 집계한다.
- 집계는 조건 간 음성 샘플링 설정이 같은지 대조한다(3.3). 팀 PyTorch 학습은 `evaluate_model(..., extra_meta={"sampling_signature": {...}})`로 설정을 남긴다.
  - 키는 `train_type`, `inverse_mode`, `num_samples`, `filtering`이다. LibKGE와 같은 형식으로, 예는 `{"train_type": "negative_sampling", "inverse_mode": "X", "num_samples": {"s": 3, "p": 0, "o": 110}, "filtering": {"s": false, "p": false, "o": false}}`.
  - 모든 실행에 기록이 없으면 경고만 나온다. 일부만 있으면 오류다.

---

## 5. 평가 규칙 요약

계획서 7절 기준이다.

- **방향**: 질병 d마다 후보 약물 전체의 점수를 매겨 정답 약물의 순위를 구한다(질병→약).
- **점수식**: score(d, CtD_inv, c). 관계 번호 CtD = 7, CtD_inv = 30(= 7 + 23)이며 `splits/relations.tsv`에서 읽는다. 역관계 없는 모델(`num_relations` 23)은 에러를 내고, 다른 방식으로 자동 전환하지 않는다. `direction="forward"`는 진단용이다.
- **세 설정**:

  | 이름 | 질의 | 후보 약물 | 쌍 수 (5 fold 합) |
  |---|---|---|---|
  | E1 (주) | 약물·질병이 모두 common | common 약물 (fold별 1,479~1,482) | 751 |
  | E2 | E1과 같음 | 전체 약물 1,552 | 751 |
  | E3 | 전체 | 전체 약물 1,552 | 755 |

- **필터**: 같은 질병의 다른 알려진 정답은 순위에서 뺀다. valid는 학습+검증 CtD(test는 보지 않음), test는 전체 CtD(`ctd_all.tsv`)로 필터한다.
- **동점**: 순위 = 1 + (더 높은 경쟁 후보 수) + 0.5 × (같은 점수 경쟁 후보 수)이다(평균 순위).
- **0 벡터**: 그 조건 학습 그래프에서 고립된 약물·질병의 표현을 0으로 바꾼다. E1 후보와 질의는 common이라 영향이 없고, E2·E3에만 영향이 있다. A′는 keep 그래프가 기준이다.
  - 모델별 결과는 다르다(`tests/test_libkge_models.py`).
    - 곱셈형(DistMult, ComplEx)에서는 고립 질병 쿼리의 약물 점수가 모두 0이라 동점이다.
    - TransE에서는 score = −‖0 + r − c‖₁이라 약물마다 점수가 다르다(계획서 7절).
    - 0 벡터 약물은 모두 −‖r‖₁로 같다.
  - `entity_embedder.normalize`가 켜진 TransE(원논문 설정)에서도 0 벡터는 정규화하지 않는다. 계획서의 평가 정책 그대로다.
- **주 지표**: E1 micro MRR이다. macro MRR(질병별 평균의 평균), hits@1/3/10, mean rank는 보조다.

---

## 6. 결과 해석 시 주의

### 질병 bootstrap은 학습 변동을 반영하지 않는다 → 판정은 2단계 구간으로

- 질병 bootstrap 구간은 seed 평균 예측을 고정하고 질병 표본만 다시 뽑는다(계획서 7절). 그래서 학습할 때마다 달라지는 변동이 들어가지 않는다.
- 이 구간은 보고서에 계속 싣지만, 판정에는 seed·질병 2단계 bootstrap 구간을 쓴다. 2단계 구간은 매 반복마다 seed도 복원추출해서 학습 변동을 근사한다.

판정 규칙(보고서에도 그대로 적힌다):

> 판정 규칙: seed·질병 2단계 bootstrap 95% 구간의 하한 > 0 이고 seed별 값이 모두 > 0 이면 "H1 지지"(I) / "양의 효과"(ΔU, ΔT), 상한 < 0 이고 seed별 값이 모두 < 0 이면 "반대 방향", 그 외는 "불확정". 질병 단독 bootstrap 구간은 계획서 7절대로 보고하지만 학습 변동을 반영하지 않으므로 판정에 쓰지 않는다.

**바꾼 이유 (7단계 사례)**

- 이전 규칙은 "질병 구간 + seed 부호 일치"였다.
- 무작위 초기화 모델(학습 안 함) 4조건 × 5 fold × seed 3개에서, 이 규칙은 ΔU를 **"반대 방향"으로 잘못 판정**했다.
  - 질병 구간은 [-0.0040, -0.0004]로 0을 피했다.
  - seed별 값 -0.0004, -0.0027, -0.0033이 모두 음수였다.
  - seed 3개의 부호는 효과가 없어도 1/4 확률로 모두 같다(특정 방향만 따지면 1/8).
- 같은 데이터의 2단계 구간은 ΔU [-0.0051, 0.0002], ΔT [-0.0027, 0.0018], I [-0.0050, 0.0012]로 모두 0을 포함한다. 새 규칙에서는 세 대비 모두 "불확정"이다.

**민감도 분석 (보고서의 "민감도 분석" 칸)**

> 민감도 분석: 위 판정에 seed별 대비 값의 t 구간(자유도 = seed 수 − 1, 95%)도 같은 방향으로 0을 피해야 한다는 조건을 더한 판정. 주 판정이 그대로 나오면 "유지", 아니면 "불확정". seed마다 모든 질병이 함께 움직이는 학습 변동(seed 3개로는 bootstrap이 과소추정)에 대한 점검이다.

- 주 판정은 위 규칙이다. 민감도 분석은 판정을 바꾸지 않고 옆 칸에 함께 보고한다.
- 주 판정이 "불확정"이면 민감도 분석도 "불확정"이다. `--preliminary`에서는 "예비"다.

**시뮬레이션** (`tests/test_decision_rule.py`, 합성 데이터, 시나리오마다 1000회, bootstrap 2000회)

- 데이터: 실제 E1 구조(쌍 751개, 질병 77개)를 썼다. 학습 잡음과 쌍 잡음을 넣고, 잡음 크기는 seed별 ΔU 표준편차가 위 무작위 모델과 같은 약 0.0015("seed sd")가 되게 맞췄다.
- 잡음 모형은 두 가지다.
  - **질병별**: 학습 잡음이 (조건, seed, 질병)마다 독립이다. 질병 bootstrap이 이미 잡는 성분이다.
  - **전역 50%**: seed별 ΔU 분산의 절반을 (조건, seed)마다 모든 질병이 함께 움직이는 전역 성분으로 두었다. 위 무작위 모델 사례(질병 구간이 0을 피함)를 일으키는 성분이다. 50%는 가정이다.
- 규칙
  - (a) 질병 구간만
  - (b) 질병 구간 + seed 부호(이전 규칙)
  - (c) 2단계 구간 + seed 부호(**현재 주 판정**)
  - (s) (c) + seed t 구간(**민감도 분석**)
- 효과 δ는 조건 B에 더한 값이다(seed sd 0.0015의 배수).
- 거짓 판정률은 "양방향 합계 / 지지 쪽만"으로 적는다. 양방향 합계는 불확정이 아닌 판정의 비율이다. 지지 쪽만은 H1처럼 방향이 정해진 주장, 즉 "H1 지지"·"양의 효과"로 잘못 판정한 비율이다.
- 몬테카를로 표준오차는 비율 0.05에서 약 0.007이다.

효과가 없을 때 거짓 판정률(양방향 합계 / 지지 쪽만):

| 잡음 모형 | 규칙 | ΔU | ΔT | I |
|---|---|---:|---:|---:|
| 질병별 | (a) | 0.083 / 0.043 | 0.073 / 0.035 | 0.080 / 0.044 |
| 질병별 | (b) | 0.063 / 0.034 | 0.059 / 0.029 | 0.062 / 0.035 |
| 질병별 | **(c) 주 판정** | **0.008 / 0.005** | **0.008 / 0.002** | **0.007 / 0.004** |
| 질병별 | (s) 민감도 | 0.002 / 0.002 | 0.004 / 0.001 | 0.004 / 0.003 |
| 전역 50% | (a) | 0.228 / 0.105 | 0.203 / 0.099 | 0.204 / 0.104 |
| 전역 50% | (b) | 0.141 / 0.071 | 0.140 / 0.076 | 0.130 / 0.068 |
| 전역 50% | **(c) 주 판정** | **0.051 / 0.023** | **0.039 / 0.017** | **0.044 / 0.021** |
| 전역 50% | (s) 민감도 | 0.027 / 0.014 | 0.020 / 0.010 | 0.020 / 0.012 |

효과가 있을 때 검출률(ΔU·I의 "양의 효과"·"H1 지지" 비율):

| 잡음 모형 | δ | ΔU (a / b / c / s) | I (a / b / c / s) |
|---|---|---|---|
| 질병별 | 1× | 0.487 / 0.418 / 0.159 / 0.090 | 0.286 / 0.227 / 0.073 / 0.037 |
| 질병별 | 2× | 0.932 / 0.892 / 0.713 / 0.439 | 0.729 / 0.650 / 0.354 / 0.202 |
| 질병별 | 3× | 0.995 / 0.987 / 0.965 / 0.727 | 0.942 / 0.904 / 0.735 / 0.466 |
| 질병별 | 4× | 1.000 / 1.000 / 0.999 / 0.905 | 0.996 / 0.989 / 0.958 / 0.698 |
| 전역 50% | 1× | 0.670 / 0.518 / 0.321 / 0.133 | 0.488 / 0.351 / 0.171 / 0.074 |
| 전역 50% | 2× | 0.980 / 0.940 / 0.871 / 0.474 | 0.881 / 0.765 / 0.586 / 0.283 |
| 전역 50% | 3× | 1.000 / 0.996 / 0.990 / 0.737 | 0.985 / 0.935 / 0.882 / 0.486 |
| 전역 50% | 4× | 1.000 / 1.000 / 1.000 / 0.885 | 1.000 / 0.995 / 0.988 / 0.713 |

효과가 있을 때 ΔT(효과 없음) 거짓 판정률은 모든 δ에서 (c) 0.008~0.011(질병별), 0.032~0.040(전역 50%)이었다.

- **이전 README의 "현재 규칙 거짓 판정 0%"는 질병별 잡음 모형(200회)에만 해당하는 값이었다.** 전역 성분이 있으면 주 판정의 거짓 판정률은 양방향 합계 약 4~5%, 지지 쪽만 약 2%다. 명목 5% 수준이다.
- 질병 단독 구간(a)은 전역 성분이 있으면 거짓 판정률이 약 20%로 오른다. 질병 구간을 판정에 쓰지 않는 이유다.
- 질병별 모형에서 주 판정이 1% 미만인 것은 2단계 bootstrap이 질병 간 분산을 seed 재표집으로 한 번 더 더하기 때문이다(보수적). 대가는 검출력이다.
- **seed 3개에서 검출 가능한 효과 크기**: 주 판정으로 80% 이상 검출하려면 ΔU는 seed sd의 약 2~3배, I는 약 3~4배가 필요하다. 민감도 분석까지 유지되려면 이보다 더 크다(4배에서 ΔU 0.89~0.91, I 0.70~0.71).

**운영 원칙: 첫 실제 실험 결과로 검출력을 다시 계산한다**

- 위 잡음 크기(seed sd 0.0015)와 전역 성분 비율(0 / 50%)은 무작위 모델과 가정에서 온 값이다.
- 첫 실제 실험(예: DistMult A~D 전부)이 나오면 seed 변동(전역 성분 포함)을 다시 추정한다.
  - seed별 대비 값의 표준편차는 보고서의 "seed 평균 ± sd" 칸에서 본다.
  - 전역 성분은 seed별 조건 평균 MRR이 모든 질병에서 함께 움직이는 정도로 본다.
- 그 값으로 `tests/test_decision_rule.py`의 `TARGET_SEED_SD`와 `NOISE_MODELS`를 바꿔 검출력을 재계산한다.
- 관심 효과 크기에서 검출력이 부족하면 **본 실험 전에 seed 수를 늘린다.**

- I > 0만으로 "후보 구성 변화가 원인"이라고 단정하지 않는다. 유전자를 제거하면 양성 관계 구성, CtD 비중, 메시지 전달 경로, epoch당 업데이트 수도 함께 바뀐다(계획서 "I의 해석 범위").

### E2·E3는 0 벡터 정책 아래의 성능이다

> "E2·E3는 조건별 고립 개체를 0 벡터로 대체하는 평가 정책 아래의 성능이며, 고립 개체에 대한 학습된 예측 성능으로 해석하지 않는다." (계획서 7절)

E2 − E3의 차이는 최대 q/755다(q는 common 밖 시험 쌍 수, 이 분할에서는 4). 보고서에 상한과 함께 나온다.

### 원논문 재현 수치와 E1은 직접 비교하지 않는다

원논문 평가(MyJob, `mrr_avg_val`)와 E1은 세 가지가 다르다.

- 방향: 원논문은 약물→질병과 질병→약물의 **양방향 평균**이다.
- 동점 처리: 원논문은 `np.argsort` 순서를 그대로 따른다(평균 순위 아님).
- 분할과 후보: 원논문은 **자체 분할**(fold 1 약물 후보 1,503개)을 쓴다.

그래서 `results/replication_*` 수치와 E1은 비교하지 않는다. 참고로 원논문 검증 필터에 시험 정답은 섞이지 않는다(`MyFile.py`가 검증 때 test 정답 파일을 읽지 않음).

---

## 7. 환경과 테스트

| 환경 | 용도 | Mac (CPU) | 서버 (GPU) |
|---|---|---|---|
| `hetkg` | 팀 PyTorch 학습·평가 (Python 3.10, torch 2.5.1) | 아래 명령 | `bash env/setup_env.sh` (CUDA 12.1 빌드) |
| `libkge` | LibKGE 학습·평가 (Python 3.9, torch 1.13.1) | 아래 명령 | `bash env/setup_libkge.sh` (CUDA 11.7, 원논문 파일 포함) |

Mac에서는 이렇게 만든다(`env/*.sh`는 CUDA 전용 torch 주소와 리눅스 `sed -i` 문법 때문에 그대로 쓰지 않는다).

```bash
# hetkg
conda create -n hetkg python=3.10 -y
conda run -n hetkg pip install torch==2.5.1 numpy pytest

# libkge
conda create -n libkge python=3.9 -y
mkdir -p external
git clone https://github.com/uma-pi1/kge.git external/kge
git -C external/kge checkout 9bca31fefbfc41d48fdc03396acd0cf42eee9dc4
printf 'torch==1.13.1\nnumpy<1.24\npandas<2\nsqlalchemy<2\nax-platform<0.4\n' > external/constraints.txt
conda run -n libkge pip install -c external/constraints.txt torch==1.13.1
conda run -n libkge pip install -c external/constraints.txt -e external/kge pytest
```

테스트 실행에는 `splits/`가 필요하다(`python src/dataprep/make_splits.py`).

```bash
conda run -n hetkg python -m pytest -p no:cacheprovider src/eval/tests -q     # LibKGE 파일·slow는 skip, 약 3분
conda run -n libkge python -m pytest -p no:cacheprovider src/eval/tests -q    # slow만 skip, 약 11분 (LibKGE 학습 포함, CPU)
conda run -n libkge python -m pytest -p no:cacheprovider src/eval/tests -q --run-slow   # slow 포함 (계획서 설정 그대로의 학습)
```

- 판정 규칙 시뮬레이션(`test_decision_rule.py`, 시나리오마다 1000회)이 약 2분 걸린다. `-s`를 주면 6절의 표를 출력한다.
- `@pytest.mark.slow`(`--run-slow` 또는 `EVAL_RUN_SLOW=1`): 허용 옵션 없이 계획서 설정(X형, num_samples 3/0/110, 계획서 검증 설정)으로 fold 1 조건 A를 2 에폭 학습하는 테스트다(`test_plan_setting_training_end_to_end`).
  - dim 8로 줄였지만 학습 그래프 전체(역관계 포함 약 450만 트리플)라 CPU에서 약 6분 걸린다.
  - 기본 실행의 LibKGE 학습 테스트는 빠르게 돌리려고 계획서 밖 설정(R형 또는 num_samples 10)을 `user.allow_nonplan_sampling: true`로 쓴다.

- `-p no:cacheprovider`는 저장소에 `.pytest_cache`를 만들지 않으려고 주는 옵션이다.
- LibKGE 테스트는 임시 폴더에 데이터셋을 만들고 작은 DistMult를 `kge start`로 학습한다.
  - `test_libkge_models.py`는 TransE(정규화 없음 / 원논문식 `entity_embedder.normalize` + dropout)와 ComplEx를 X형으로 학습한다.
  - 래퍼 점수가 LibKGE 자체 `score_sp`와 같은지 대조한다(원본 대조). 자식 프로세스는 전체 시간 제한(900초) 안에서 기다리고, 예외가 나거나 시간을 넘기면 프로세스 그룹째 종료한다.

---

## 8. 계획서에 아직 기록되지 않은 평가 결정

팀이 `docs/data_prep_plan.md`에 반영할 때 참고할 목록이다.

1. **점수식**: 주 평가는 score(d, CtD_inv, c)다. 계획서 5·7절은 "점수식은 학습 시작 전에 확정한다"로만 되어 있다. 근거는 약물 대체 음성이 CtD_inv에서 학습된다는 점이다(5절).
2. **판정 규칙**: seed·질병 2단계 bootstrap 95% 구간과 seed별 부호 일관성을 함께 본다(6절의 규칙 문장). 질병 단독 구간은 계획서 7절대로 보고하지만 판정에는 쓰지 않는다.
   - 근거는 무작위 모델 사례와 시뮬레이션(1000회, 잡음 모형 2개)이다.
   - 효과가 없을 때 주 판정의 거짓 판정률(양방향 합계)은 질병별 모형 0.7~0.8%, 전역 50% 모형 3.9~5.1%다. 이전 규칙은 각각 5.9~6.3%, 13~14%였다.
   - 검출에 필요한 효과 크기(ΔU는 seed sd의 약 2~3배, I는 약 3~4배)도 함께 적는다.
   - **민감도 분석**: 주 판정에 seed t 구간(자유도 seed 수 − 1) 조건을 더한 판정을 "유지 / 불확정"으로 옆에 보고한다. 판정 자체는 바꾸지 않는다.
   - **운영 원칙**: 첫 실제 실험으로 seed 변동(전역 성분 포함)을 다시 추정해 검출력을 재계산하고, 부족하면 본 실험 전에 seed 수를 늘린다(6절).
3. **seed·질병 2단계 bootstrap**: 매 반복마다 seed를 seed 수만큼, 질병을 질병 수만큼 복원추출한다. 모든 조건에 같은 표본을 쓰며, 판정에 쓰는 구간이다. seed가 3개라 거친 구간이다.
4. **학습 방식 차단**: KvsAll·1vsAll(negative sampling이 아닌 학습)은 2×2 설계 전제와 맞지 않아 에러로 막는다. 학습 중 음성 필터링은 6절대로 막는다(명시적 허용 옵션은 있음).
   - 역관계 방식은 X형(역관계 트리플을 데이터에 넣음)만 계획서 5절과 같다고 본다.
   - LibKGE `reciprocal_relations_model`(R형)은 CtD_inv의 약물 대체 음성이 `num_samples.s`(3)개뿐이라 에러로 막는다. `num_samples`가 s 3 / p 0 / o 110이 아닐 때도 막는다. LibKGE 기본값 o = −1은 s와 같아진다.
   - 둘 다 명시적 허용 옵션 `user.allow_nonplan_sampling: true`가 있다. 이때 결과는 `sampling_verified: false`로 남는다.
   - 집계는 허용 여부와 상관없이 조건 간 샘플링 설정이 같아야 한다.
5. **LibKGE 검증**: `valid.last: false`를 필수로 한다(2 에폭마다만 검증. `max_epochs`와 상관없이 `true`면 에러). early stopping은 LibKGE 규칙을 따른다(최고값이 여러 번이면 가장 이른 것, patience 10, 최대 200 에폭).
6. **LibKGE 데이터셋**: 기본은 X형(역관계 `<이름>_inv`)이다. 개체는 그 조건 학습 그래프의 연결 노드만 넣는다. 학습 때 데이터 폴더의 번호표 sha256을 체크포인트 trace에 남기고 평가 때 대조한다. remove 조건의 LibKGE `valid.del`/`test.del`에서는 그래프에 없는 약물이 낀 쌍을 뺀다(평가에는 영향 없음).
7. **집계**: hits@10과 mean rank는 seed별 순위를 평균해서 낸다. bootstrap 질병 수는 test 쌍이 있는 질병 77개다(전체 질병 137개가 아님).
