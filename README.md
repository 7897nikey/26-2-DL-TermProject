# 26-2 Deep Learning Term Project

Hetionet 기반 약물 재창출에서 유전자 제거 효과가 negative sampling 방식에 따라 달라지는지 검증한다.

- 기준 논문: Ratajczak et al. (2022), [BMC Bioinformatics](https://doi.org/10.1186/s12859-022-04608-y)
- 모델: TransE(재현), DistMult, R-GCN 인코더 + DistMult 디코더
- 중간발표(12주차) 목표: DistMult까지 결과 확인

## 실험 설계

| 조건 | 학습 그래프 | 오답(negative) 후보 |
|---|---|---|
| A | 유전자 유지 | 그래프에 연결된 노드 전체 |
| B | 유전자 제거 | 그래프에 연결된 노드 전체 |
| C | 유전자 유지 | 같은 유형의 노드만 |
| D | 유전자 제거 | 같은 유형의 노드만 |
| A′ (보조) | 유전자 유지 | B와 같은 후보 |

- ΔU = MRR(B) − MRR(A)
- ΔT = MRR(D) − MRR(C)
- I = ΔU − ΔT (가설: I > 0)
- A′ − A는 오답 후보를 B와 같게 바꾼 효과, B − A′는 오답 후보를 고정하고 그래프를 바꾼 효과로 본다.

## 원논문 재현 결과

TransE, fold 1, 시험셋 양방향 평균이다. 자세한 내용은 `results/replication_20261103_transe.md`

| 지표 | 논문 Original | 재현 Original | 논문 No Gene | 재현 No Gene |
|---|---:|---:|---:|---:|
| MRR | 0.223 | 0.226 | 0.338 | 0.334 |
| Mean Rank | 98 | 101.5 | 75 | 68.1 |
| Hits@10 | 0.377 | 0.399 | 0.526 | 0.537 |

## 데이터 분할

- CpD(완화) 관계 390개를 제거한다. 원논문과 같은 처리다.
- CtD(치료) 755개를 seed 0으로 섞어 5 fold로 나눈다. fold마다 시험 151개, 검증 151개, 학습 453개다.
- 분할을 먼저 한 뒤 유전자를 제거한다. 그래서 유전자 유지/제거 조건의 시험·검증 문제가 같다.
- 약물·질병 오답 후보와 주 평가 후보는 두 그래프에서 모두 살아남은 약물·질병으로 맞춘다. 이 집합은 fold마다 계산한다.
- 자세한 규칙은 `docs/data_prep_plan.md`에 있다.

### 생성

```bash
bash env/get_data.sh
python src/dataprep/make_splits.py
```

`splits/`는 같은 코드로 다시 만들고 `splits/manifest.json`의 해시로 같은지 확인한다.

### 조건별 파일

경로 기준은 `splits/fold{k}/`이다.

| 조건 | 학습 | 오답 후보 |
|---|---|---|
| A | `keep/train.tsv` | `keep/neg_pool_U.txt` |
| A′ | `keep/train.tsv` | `remove/neg_pool_U.txt` |
| B | `remove/train.tsv` | `remove/neg_pool_U.txt` |
| C | `keep/train.tsv` | `keep/neg_pool_T.txt` |
| D | `remove/train.tsv` | `remove/neg_pool_T.txt` |

### 파일 형식

- 트리플: `머리ID  관계ID  꼬리ID` (탭 구분, 정수). 역관계는 파일에 없고 로더에서 붙인다.
- 오답 후보: 한 줄에 ID 하나. 유형은 `splits/entities.tsv`에서 찾는다.
- 평가 후보: `candidates_common.txt`(주 평가), `candidates_full.txt`(보조)
- 필터용 정답: `splits/ctd_all.tsv`

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `src/dataprep/` | 데이터 점검, 분할 생성 |
| `src/train/` | 학습 코드 |
| `src/models/` | 모델 |
| `src/eval/` | 평가 |
| `src/bench/` | GPU 시간·메모리 측정 |
| `src/replication/`, `configs/replication/` | 원논문 재현 |
| `env/`, `jobs/` | 환경 설치, 서버 job 스크립트 |
| `docs/`, `results/` | 계획서, 결과 기록 |

## 서버 실행

```bash
bash env/setup_env.sh      # 학습 환경, 로그인 노드에서 한 번만
bash env/setup_libkge.sh   # 재현 환경, 로그인 노드에서 한 번만

jobsubmit -p a5000 -c 3 -m 20G -G 1 -t 0-06:00:00 bash jobs/replicate_transe.sh nogene
jobsubmit -p a5000 -c 3 -m 20G -G 1 -t 1-00:00:00 bash jobs/replicate_transe.sh full
```

- 저장소는 `~/workspace` 아래에 둔다.
