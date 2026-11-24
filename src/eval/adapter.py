"""평가 연결부: 학습된 모델 → records.rank_queries가 받는 score_fn(diseases, drugs).

모델 담당자 안내 (평가가 모델에 요구하는 것)
-------------------------------------------
- model.num_relations : int
    역관계를 포함한 관계 수. 현재 46 (원래 관계 23 + 역관계 23).
    역관계 번호 = 원래 번호 + 원래 관계 수 (src/train/dataset.py add_inverse_relations 규칙).
- model.entity_representations() -> Tensor [num_entities, dim]
    평가에 쓸 최종 개체 표현.
    TransE/DistMult는 임베딩 표 그대로,
    R-GCN은 해당 조건의 학습 그래프(train.tsv + 역관계)로 인코더를 한 번 돌린 결과.
- model.score_with(h, rel_id, t) -> Tensor [B, M]
    h: [B, dim], t: [M, dim], rel_id: int. 모든 (h_i, t_j) 쌍의 점수. 클수록 참.
- model.training : bool, model.eval(), model.train(mode=True)
    nn.Module과 같은 의미. 평가는 모드를 기억했다가 끝나면 되돌린다 (run_eval.py).

entity_embedding / relation_embedding(nn.Embedding)만 있는 DistMult 모델(예: src/train/dummy_model.py의
DummyModel)은 EmbeddingDistMult(model)로 감싸면 위 규약을 만족한다.

평가 점수 (docs/data_prep_plan.md 5·7·8절)
- direction="inverse" (기본, 주 평가): score(d, CtD_inv, c). 약물 대체 음성은 CtD_inv에서 학습되므로.
- direction="forward" (진단용): score(c, CtD, d).
- zero_isolated=True: 해당 조건의 학습 그래프에서 고립된 Compound·Disease의 표현을 0 벡터로 바꾼다
  (E2·E3에만 영향. E1 후보·쿼리는 두 그래프 모두에서 연결된 common이라 영향 없음).
  A_prime은 keep 그래프 기준이다(음성 후보 때문에 0으로 바꾸지 않는다).
"""
import functools
import json
import sys
from pathlib import Path

try:
    import torch
except ImportError:  # 그래프 계산 함수는 torch 없이도 쓸 수 있게
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ranking import read_tsv, read_ids  # noqa: E402

CONDITIONS = ("A", "A_prime", "B", "C", "D")
EXPECTED_VARIANT = {"A": "keep", "A_prime": "keep", "C": "keep", "B": "remove", "D": "remove"}
INVERSE_GUARD_MSG = "계획서 5절: 역관계 학습 필수, 관계 표 크기는 num_relations(46)"


def _need_torch():
    if torch is None:
        raise ImportError("adapter의 모델 연결 기능에는 torch가 필요하다")


class EmbeddingDistMult:
    """entity_embedding / relation_embedding(nn.Embedding)을 가진 DistMult 모델을 평가 규약에 맞춰 감싼다."""

    def __init__(self, model):
        self.model = model

    @property
    def num_relations(self):
        return self.model.relation_embedding.num_embeddings

    @property
    def training(self):
        return self.model.training

    def train(self, mode=True):
        self.model.train(mode)
        return self

    def eval(self):
        self.model.eval()
        return self

    def entity_representations(self):
        return self.model.entity_embedding.weight

    def score_with(self, h, rel_id, t):
        r = self.model.relation_embedding.weight[rel_id]  # [dim]
        return (h * r) @ t.T  # Σ_k h_ik · r_k · t_jk


def relation_ids(splits_dir):
    """{"CtD", "n_original", "CtD_inv"} — splits/relations.tsv에서 읽는다."""
    rows = read_tsv(Path(splits_dir) / "relations.tsv")
    ids = [int(i) for i, _ in rows]
    if ids != list(range(len(rows))):
        raise ValueError("relations.tsv 번호가 0부터 연속이 아니다")
    by_name = {name: int(i) for i, name in rows}
    ctd, n = by_name["CtD"], len(rows)
    return {"CtD": ctd, "n_original": n, "CtD_inv": ctd + n}


def graph_variant(splits_dir, condition):
    """조건의 학습 그래프 변형(keep/remove). manifest의 conditions[...]["train"]에서 읽는다."""
    if condition not in CONDITIONS:
        raise ValueError(f"모르는 조건: {condition!r} (가능: {list(CONDITIONS)})")
    manifest = json.loads((Path(splits_dir) / "manifest.json").read_text(encoding="utf-8"))
    train = manifest["conditions"][condition]["train"]  # 예: "keep/train.tsv"
    variant = Path(train).parent.as_posix()
    if Path(train).name != "train.tsv" or variant != EXPECTED_VARIANT[condition]:
        raise ValueError(f"manifest의 조건 {condition} 학습 파일이 예상과 다르다: {train}")
    return variant


def isolated_entities(splits_dir, fold, variant):
    """해당 fold·변형의 학습 그래프에서 고립된 (Compound ID 목록, Disease ID 목록).

    train.tsv(keep은 220만 줄)를 읽는 데 1~2초 걸려서, 에폭마다 부르는 validate를 위해 결과를 캐시한다.
    같은 프로세스 안에서 splits/를 다시 만들면 캐시가 낡으므로 isolated_entities.cache_clear()를 부른다.
    """
    c, d = _isolated_cached(str(Path(splits_dir).resolve()), int(fold), variant)
    return list(c), list(d)


@functools.lru_cache(maxsize=None)
def _isolated_cached(splits_dir, fold, variant):
    root = Path(splits_dir)
    fd = root / f"fold{fold}" / variant
    connected = set()
    for h, _r, t in read_tsv(fd / "train.tsv"):
        connected.add(int(h))
        connected.add(int(t))
    if connected != read_ids(fd / "neg_pool_U.txt"):
        raise ValueError(f"{fd}: 연결 노드 != neg_pool_U.txt")

    compounds, diseases = [], []
    for i, _name, k in read_tsv(root / "entities.tsv"):
        i = int(i)
        if i in connected:
            continue
        if k == "Compound":
            compounds.append(i)
        elif k == "Disease":
            diseases.append(i)
    return tuple(compounds), tuple(diseases)


isolated_entities.cache_clear = _isolated_cached.cache_clear


def score_matrix(model, rep, diseases, drugs, direction, rel_id):
    """[질병 x 약물] float64 numpy. rep는 이미 (필요하면 0 처리된) 개체 표현."""
    _need_torch()
    dev = rep.device
    d = rep[torch.as_tensor(list(diseases), dtype=torch.long, device=dev)]
    c = rep[torch.as_tensor(list(drugs), dtype=torch.long, device=dev)]
    with torch.no_grad():
        if direction == "inverse":
            s = model.score_with(d, rel_id, c)
        elif direction == "forward":
            s = model.score_with(c, rel_id, d).T
        else:
            raise ValueError(f"direction은 'inverse' 또는 'forward': {direction}")
    s = s.detach().to("cpu", torch.float64).numpy()
    if s.shape != (len(diseases), len(drugs)):
        raise ValueError(f"score_with 결과 모양 {s.shape} != {(len(diseases), len(drugs))}")
    return s


def make_score_fn(model, splits_dir, fold, condition, direction="inverse", zero_isolated=True):
    """(score_fn, info). score_fn(diseases, drugs) -> np.float64 [질병 x 약물]."""
    _need_torch()
    for attr in ("num_relations", "entity_representations", "score_with", "eval", "train", "training"):
        if not hasattr(model, attr):
            raise TypeError(f"모델에 {attr}가 없다. adapter.py 맨 위 '모델 담당자 안내' 참고"
                            " (임베딩 DistMult는 EmbeddingDistMult로 감싼다)")
    if direction not in ("inverse", "forward"):
        raise ValueError(f"direction은 'inverse' 또는 'forward': {direction}")

    rel = relation_ids(splits_dir)
    rel_id = rel["CtD_inv"] if direction == "inverse" else rel["CtD"]
    if direction == "inverse" and model.num_relations <= rel["CtD_inv"]:
        raise ValueError(f"num_relations={model.num_relations}라 CtD_inv({rel['CtD_inv']})가 없다. "
                         f"{INVERSE_GUARD_MSG}")
    if rel_id >= model.num_relations:
        raise ValueError(f"관계 번호 {rel_id}가 num_relations={model.num_relations} 밖이다")

    variant = graph_variant(splits_dir, condition)
    iso_c, iso_d = isolated_entities(splits_dir, fold, variant)
    n_entities = len(read_tsv(Path(splits_dir) / "entities.tsv"))

    model.eval()
    with torch.no_grad():
        rep = model.entity_representations().detach().clone()  # 한 번만 계산, 모델 파라미터와 분리
    if rep.dim() != 2 or rep.shape[0] != n_entities:
        raise ValueError(f"entity_representations 모양 {tuple(rep.shape)}: [{n_entities}, dim]이어야 한다")
    if zero_isolated and (iso_c or iso_d):
        rep[torch.as_tensor(iso_c + iso_d, dtype=torch.long, device=rep.device)] = 0

    def score_fn(diseases, drugs):
        return score_matrix(model, rep, diseases, drugs, direction, rel_id)

    info = {"direction": direction, "relation_id": rel_id, "graph_variant": variant,
            "zero_isolated": zero_isolated,
            "n_isolated_compound": len(iso_c), "n_isolated_disease": len(iso_d)}
    return score_fn, info
