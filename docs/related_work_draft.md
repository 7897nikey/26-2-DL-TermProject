# 선행연구

## 2. 선행연구

### 2.1 지식 그래프 기반 약물 재창출과 Hetionet

약물 재창출(drug repurposing)은 이미 승인된 약물의 새로운 적응증을 찾는 접근으로, 신약 개발에 드는 비용과 시간, 낮은 성공률을 줄일 수 있다는 점에서 주목받아 왔다(Himmelstein et al., 2017). 이를 계산적으로 수행하기 위해 서로 다른 생의학 자원을 하나의 그래프로 통합하는 방식이 제안되었으며, 그 대표적인 예가 Hetionet이다. Himmelstein et al.(2017)은 29개의 공개 자원을 통합하여 11종의 노드 47,031개와 24종의 관계 2,250,197개로 구성된 이종 네트워크를 구축하였다. 이 그래프는 화합물, 질병, 유전자, 해부학적 구조, 경로, 생물학적 과정, 분자 기능, 세포 구성요소, 약물 계열, 부작용, 증상을 연결한다. 저자들은 기존 치료 755건을 정답으로 삼아 치료 관계를 구분하는 네트워크 패턴을 학습하였고, 노드 차수는 유지한 채 간선의 특이성만 제거한 치환 네트워크를 대조군으로 사용하여 관찰된 성능이 실제 경로에서 비롯되는 정도를 평가하였다.
이후 Hetionet은 지식 그래프 임베딩(knowledge graph embedding, KGE) 모델의 링크 예측 벤치마크로도 활용되었다. 지식 그래프는 사실을 (머리 개체, 관계, 꼬리 개체)의 삼중항(triplet)으로 저장하며, KGE 모델은 그래프에 존재하는 삼중항에 높은 점수를 부여하도록 개체와 관계의 벡터 표현을 학습한다. 학습에는 거짓 삼중항이 필요한데, 일반적으로 참인 삼중항의 머리 또는 꼬리 개체를 다른 개체로 치환하여 생성한다. 이 과정을 negative sampling이라 한다. 약물 재창출은 화합물과 질병 사이의 치료 관계 하나를 예측하는 문제에 해당한다. 그러나 KGE 모델은 그래프의 모든 관계를 동시에 최적화하므로, 치료 관계처럼 전체 삼중항에서 차지하는 비중이 작은 관계의 경우 해당 관계에 대한 학습이 충분히 이루어지지 않을 수 있다(Ratajczak et al., 2022).

### 2.2 유전자 노드 제거와 예측 성능

이러한 문제의식에서 Ratajczak et al.(2022)은 과제와 무관한 정보를 그래프에서 제거하는 과제 중심 필터링을 제안하였다. 저자들은 메타패스 기반 무작위 보행으로 Hetionet(전처리 후 개체 45,158개, 삼중항 2,249,807개)을 개체 19,364개, 삼중항 1,516,799개로 축소하였다. 그 결과 개체 수가 약 60% 감소하였음에도 다섯 가지 KGE 모델(TransE, RESCAL, DistMult, ComplEx, ConvE)의 예측 성능이 최대 40.8%, 평균 20.6% 향상되었다고 보고하였다. 저자들은 이와 별도로 특정 유형의 개체를 모두 제거하는 절제(ablation) 실험을 수행하였다. 대부분의 개체 유형에서는 제거 시 예측 성능이 하락한 반면, 유전자 노드를 모두 제거한 경우에는 성능이 오히려 상승하였음을 보고하였다.

저자들은 이 현상의 원인을 실험으로 규명하지는 않았으며, 여러 가능성을 논의에서 제시하는 데 그쳤다. 첫째, 필터링 이후 음성 표본(negative sample)이 양성 표본과 더 유사해져 학습 신호의 정보량이 커졌을 가능성이다. 실제로 Hetionet에서 양성과 음성 표본의 점수 분포 간 엔트로피는 0.104에서 0.120으로 증가하였으나, DRKG에서는 0.074에서 0.032로 감소하여 방향이 일치하지 않았다. 둘째, 유전자는 개체 수가 많은 데 비해 약물–질병 치료 예측에 대한 신호 대 잡음비(signal-to-noise ratio)가 낮아 negative sampling 환경에서 학습에 도움이 되지 않을 가능성이다. 셋째, 필터링으로 평균 차수가 증가하고 화합물과 질병의 상대적 비중이 커졌을 가능성이다. 넷째, DRKG에서는 유전자를 모두 제거하면 다수의 화합물과 질병이 그래프에서 연결을 잃어 쉬운 음성 표본이 되고, 이것이 성능을 인위적으로 높일 수 있다는 점이다. 아울러 저자들은 유전자를 모두 제거하면 약물과 질병 사이의 기전적 해석 근거가 사라지므로 이 방법이 실제 적용에는 적절하지 않을 수 있다고 지적하였다. 이상의 논의는 가설의 형태로 제시되었으며, 정보의 손실이 미치는 효과와 음성 표본 후보의 변화가 미치는 효과를 분리하여 검증한 결과는 포함되어 있지 않다.

### 2.3 그래프 크기, 구조 및 평가 설정의 영향

기존 문헌을 검토한 결과, Hetionet에서 유전자 노드만을 단독으로 제거하여 성능 변화의 원인을 독립적으로 재현·규명한 연구는 아직 보고되지 않았다. 다만 그래프에 데이터를 더 추가하는 것이 항상 성능 향상으로 이어지지는 않는다는 간접적인 증거는 보고되어 있다. Cattaneo et al.(2025)은 Hetionet과 이를 확장한 PharMeBINet을 포함한 다섯 종의 생의학 그래프를 비교하였다. 두 그래프가 공유하는 삼중항을 대상으로 평가한 결과, 더 큰 PharMeBINet으로 학습한 모델이 후보 꼬리 집합과 임베딩 크기를 동일하게 맞춘 조건에서도 Hetionet으로 학습한 모델보다 일관되게 낮은 성능을 보였다. 저자들은 머리 개체의 출차수와 연결된 관계 유형의 수가 늘어나 과제와 무관한 삼중항이 임베딩의 질을 저하시켰을 가능성을 제기하였으나, 이는 가설로 남아 있다.

같은 연구는 예측 성능이 개체의 차수와 후보 집합의 크기에 크게 좌우됨도 보여 주었다. 꼬리 개체의 차수가 높을수록, 동일 관계에서 머리 개체의 출차수가 낮을수록 정확도가 높았으며, 후보 집합이 작을수록 무작위 순위로도 MRR이 높아진다는 점이 지적되었다. Hetionet의 약물–질병 예측은 꼬리로 등장하는 질병이 91개에 불과하여 비교적 쉬운 과제로 분석되었다(Cattaneo et al., 2025). 이는 그래프에서 개체를 제거할 때 차수 분포와 음성 표본 후보가 함께 달라지므로, 성능 변화를 단일 원인에 귀속시키기 어려움을 시사한다.

또한 KGE 모델의 성능은 모델 구조 외의 실험 설정에 민감하다. Bonner et al.(2022)은 Hetionet과 BioKG에서 유전자–질병 우선순위 과제(gene–disease prioritization)를 대상으로 다섯 가지 KGE 모델을 평가하여, 학습 설정, 하이퍼파라미터, 초기화 시드, 데이터 분할이 성능과 모델 간 순위에 상당한 영향을 미침을 보였다. 또한 생의학 그래프에서는 임베딩 차원과 음성 표본 수를 크게 설정해야 하였고, 같은 모델이라도 Hetionet과 BioKG에서 최적의 하이퍼파라미터가 달랐다. 따라서 단일 시드와 단일 분할에서 관찰된 성능 차이는 실험 변동과 구분되어야 한다.

그래프를 구성하는 정보와 그 구조적 성질의 효과를 구분하려는 시도로는 대조군을 사용하는 연구가 있다. Caranzano et al.(2025)은 경로(pathway) 정보를 사용하는 15종의 딥러닝 모델을, 경로 정보를 동일한 희소도의 무작위 연결로 대체한 모델과 각각 20회씩 비교하였다. 그 결과 모든 모델에서 무작위 모델이 동등하거나 더 나은 성능을 보였고, 이로부터 성능 향상이 생물학적 정보보다 희소성에서 비롯될 수 있다고 해석하였다. 다만 이 연구는 오믹스 표 데이터를 입력으로 하는 신경망을 대상으로 하였으므로 지식 그래프 링크 예측에 직접 적용되지는 않는다. Generale et al.(2022) 역시 R-GCN을 그래프 요약에서 학습한 뒤 원본 그래프로 옮겨 추론하여, AIFB, MUTAG, AM 데이터셋의 노드 분류에서 원본 학습과 비슷하거나 더 높은 정확도를 얻은 경우가 많았다고 보고하였다. 그러나 이 연구도 링크 예측이나 생의학 데이터를 다루지 않았으며, 저자들은 더 큰 그래프에서의 성립 여부는 추가 검증이 필요하다고 밝혔다. 두 연구는 그래프의 정보량을 줄이거나 바꾸어도 성능이 유지될 수 있다는 방법론적 시사점을 제공하는 데 그친다.

### 2.4 Negative sampling의 영향

음성 표본의 구성은 학습 신호의 질을 좌우한다. Hubert et al.(2024)은 관계의 정의역(domain)과 치역(range) 제약에 부합하는 개체로 구성된 음성 표본을 의미상 타당한 고품질 음성 표본으로 정의하고, 이러한 음성 표본과 그렇지 않은 음성 표본을 구분하여 다루는 손실 함수를 제안하였다. 세 가지 일반 지식 그래프(FB15k187, DBpedia77k, Yago14k)에서 다수의 KGE 모델에 적용한 결과, MRR과 Hits@10이 대체로 향상되었고 의미적 정합성을 나타내는 Sem@K도 개선되었다. 이 결과는 음성 표본 선택이 동일한 그래프에서도 성능을 바꿀 수 있음을 보여 주지만, 생의학 그래프에서 검증된 것은 아니다.

생의학 영역에서도 음성 표본의 정의가 결과에 영향을 준다는 점은 보고되어 있다. Aisopos & Paliouras(2023)는 폐암 관련 문헌에서 구축한 지식 그래프로 약물–유전자 상호작용을 예측하면서, 알려진 상호작용이 없는 쌍을 모두 음성으로 간주하였다. 양성 대 음성의 비율이 약 1:54로 불균형하였으므로 1:1, 1:10, 1:54의 비율을 각각 시험하였다. 한편 임베딩 점수를 직접 사용한 결과는 매우 낮았고, 임베딩을 분류기의 입력으로 사용한 경우 R-GCN과 TransE가 높은 F1을 보였다. 또한 허브 노드로 인해 대부분의 노드가 몇 단계 안에 서로 연결되어 긴 경로가 의미를 잃는다고 보고하였다. 이 연구는 유전자 제거를 다루지 않았으나, 음성 표본의 구성과 허브 노드가 예측에 영향을 준다는 점에서 본 연구와 문제의식을 공유한다.

### 2.5 연구 공백

종합하면, 선행연구는 그래프에서 과제와 무관한 정보를 줄이면 성능이 오를 수 있음을 보였다(Cattaneo et al., 2025; Ratajczak et al., 2022). 그러나 Ratajczak et al.(2022)은 음성 표본 후보의 변화를 원인으로 추정하면서도 이를 정보 손실의 효과와 분리하여 검증하지 않았다. Cattaneo et al.(2025)은 음성 표본 설정을 고정한 상태에서 차수에 관한 가설을 제시하는 데 그쳤다. Bonner et al.(2022)과 Hubert et al.(2024)은 각각 실험 변동과 음성 표본의 질을 다루었으나 그래프를 변경하지 않았다. 대조군을 사용한 연구들은 그래프 링크 예측이 아닌 다른 과제를 대상으로 하였다. 따라서 Hetionet에서 유전자를 제거했을 때의 성능 변화가 유전자를 매개로 한 생물학적 경로 정보의 손실 때문인지, 혹은 음성 표본 후보의 변화 때문인지를 실험으로 분리한 연구는 확인되지 않는다.

본 연구에서는 이러한 공백을 다룬다. 유전자의 유지와 제거, 그리고 음성 표본 후보 풀의 구성을 교차한 2×2 설계에 통제 조건을 추가하여 정보 손실의 효과와 음성 표본 변화의 효과를 분리한다. 또한 다중 시드와 5-fold 분할을 사용하여 성능 차이가 실험 변동에 의한 것인지를 함께 평가한다.

## 참고문헌

Aisopos, F., & Paliouras, G. (2023). Comparing methods for drug–gene interaction prediction on the biomedical literature knowledge graph: Performance versus explainability. *BMC Bioinformatics, 24*, Article 272. https://doi.org/10.1186/s12859-023-05373-2

Bonner, S., Barrett, I. P., Ye, C., Swiers, R., Engkvist, O., Hoyt, C. T., & Hamilton, W. L. (2022). Understanding the performance of knowledge graph embeddings in drug discovery. *Artificial Intelligence in the Life Sciences*, 2, Article 100036. https://doi.org/10.1016/j.ailsci.2022.100036

Caranzano, I., Pancotti, C., Rollo, C., Sartori, F., Liò, P., Fariselli, P., & Sanavia, T. (2025). *Sparsity is all you need: Rethinking biological pathway-informed approaches in deep learning* [Preprint]. arXiv. https://arxiv.org/abs/2505.04300

Cattaneo, A., Luschi, C., Justus, D., Bonner, S., Martynec, T., Morrissey, E., & Barrett, I. P. (2025). The role of graph topology in the performance of biomedical knowledge graph completion models. *Bioinformatics*, 41(10), Article btaf547. https://doi.org/10.1093/bioinformatics/btaf547

Generale, A., Blume, T., & Cochez, M. (2022). Scaling R-GCN training with graph summarization. In *Companion Proceedings of the Web Conference 2022* (WWW '22 Companion). ACM. https://doi.org/10.1145/3487553.3524719

Himmelstein, D. S., Lizee, A., Hessler, C., Brueggeman, L., Chen, S. L., Hadley, D., Green, A., Khankhanian, P., & Baranzini, S. E. (2017). Systematic integration of biomedical knowledge prioritizes drugs for repurposing. *eLife, 6*, e26726. https://doi.org/10.7554/eLife.26726

Hubert, N., Monnin, P., Brun, A., & Monticolo, D. (2024). Treat different negatives differently: Enriching loss functions with domain and range constraints for link prediction. In A. Meroño Peñuela et al. (Eds.), *The Semantic Web: 21st International Conference*, ESWC 2024, Hersonissos, Crete, Greece, May 26–30, 2024, Proceedings, Part I (pp. 22–40). Springer. https://doi.org/10.1007/978-3-031-60626-7_2

Ratajczak, F., Joblin, M., Ringsquandl, M., & Hildebrandt, M. (2022). Task-driven knowledge graph filtering improves prioritizing drugs for repurposing. *BMC Bioinformatics, 23*, Article 84. https://doi.org/10.1186/s12859-022-04608-y