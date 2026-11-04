# 원논문 재현: Ratajczak et al. (2022) TransE, Hetionet fold 1 (2026-11-03)

실행: `jobs/replicate_transe.sh {full,nogene}`, A5000, seed 0, LibKGE 9bca31f + metafilter-experiment d1aca45.
평가: 원논문 evaluate_test.py (약물×질병 행렬, filtered, CxD·DxC 평균). 비교 기준: 원논문 보충자료 Table S9.
Original MRR은 본문 Table 2(Hetionet TransE Original 0.2232)와도 일치. No Gene 수치는 보충자료(S9)에만 있음.

| 시험셋 (양방향 평균) | 원논문 Original | 우리 Original | 원논문 No Gene | 우리 No Gene |
|---|---|---|---|---|
| MRR | 0.223 | 0.226 | 0.338 | 0.334 |
| Mean Rank | 98 | 101.5 | 75 | 68.1 |
| Hits@10 | 0.377 | 0.399 | 0.526 | 0.537 |

- 유전자 제거 효과: 원논문 MRR +52%, 우리 +48% → 방향과 크기 모두 재현.
- Original은 fold 1 TransE 최적 설정이 공개되지 않아 No Gene 설정을 그대로 썼는데도 원논문 값과 거의 같음.
- No Gene 방향별 MRR: 약물→질병 0.479, 질병→약물 0.188 (질병→약물이 훨씬 어려움).
- No Gene 평가 후보에는 그래프에서 빠진 약물 44개·질병 2개가 0 벡터로 포함됨 (원논문 방식).
- 원본 CSV: 서버 `results/replication/*.csv`
