"""LibKGE 체크포인트 → 평가 모델 규약(adapter.py 맨 위 "모델 담당자 안내") 래퍼.

LibKGE(uma-pi1/kge, 팀 고정 커밋 9bca31fe) API를 쓴다. kge는 함수 안에서 import하므로 kge가 없는 환경
(hetkg)에서도 이 파일을 import할 수 있다. Python 3.9 호환.

지원하는 역관계 방식
- X형 (계획서 5절, 기본): 역관계가 데이터에 별도 관계로 들어 있음(원논문 *-with-inverse 방식, 예: CtD_inv) +
       일반 모델. 정방향·역방향 트리플 모두에 head 3 / tail 110 음성이 적용된다.
- R형 (계획서 밖): 정방향만 있는 데이터 + model: reciprocal_relations_model
       우리 역관계 번호(r + 23) → LibKGE 번호(LibKGE의 r 번호 + LibKGE 관계 수).
       LibKGE는 s 자리 오염을 score(o, r_inv, s')로 계산하므로 CtD_inv가 보는 약물 대체 음성은 num_samples.s(3)개뿐이다.
       계획서 5절과 다르므로 check_sampling이 막는다 (user.allow_nonplan_sampling: true면 경고 + sampling_verified=False).
- 역관계가 없는 일반 모델: num_relations = 23 → adapter의 inverse 가드가 ValueError를 낸다

주의
- LibKGE 체크포인트에는 개체·관계 번호표가 없다. 학습 때 쓴 LibKGE 데이터 폴더(config의 dataset.name)가
  평가 시점에도 같은 경로에 있어야 한다. 번호 순서가 다른 폴더를 쓰면 임베딩이 조용히 뒤섞이므로,
  libkge_job이 검증 trace에 entity_ids.del·relation_ids.del의 sha256을 남기고(체크포인트의 valid_trace에 저장),
  체크포인트를 읽을 때 지금 데이터 폴더의 파일과 대조한다. 다르면 ValueError, 기록이 없으면 id_map_verified=False.
- 외부 id(entity_ids.del / relation_ids.del 두 번째 열)는 우리 정수 번호 또는 이름
  (예: Compound::DB00945, CtD) 중 한 가지 형식이어야 한다. 자동 판별한다.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter  # noqa: E402
import ranking  # noqa: E402
import run_eval  # noqa: E402

N_ORIGINAL_RELATIONS = 23
PLAN_NUM_SAMPLES = {"s": 3, "p": 0, "o": 110}  # 계획서 6절: head 3, tail 110, 관계 대체 없음
ALLOW_NONPLAN_KEY = "user.allow_nonplan_sampling"
ID_MAP_KEYS = ("entity_ids", "relation_ids")
AUTO_SUFFIXES = ("_inv", "_inverse", "_reciprocal", "_rev", "_reverse", "-inv", "-inverse")


def _our_entities(splits_dir):
    rows = ranking.read_tsv(Path(splits_dir) / "entities.tsv")
    return {name: int(i) for i, name, _k in rows}, len(rows)


def _our_relations(splits_dir):
    rows = ranking.read_tsv(Path(splits_dir) / "relations.tsv")
    return {name: int(i) for i, name in rows}, len(rows)


def _as_index(ext, n):
    """외부 id가 우리 정수 번호 형식이면 그 번호, 아니면 None. ("07"처럼 정규형이 아닌 것은 거부)"""
    if ext.isdigit() and str(int(ext)) == ext and int(ext) < n:
        return int(ext)
    return None


def detect_id_format(ext_ids, name_to_id, n, what):
    """외부 id 목록 → ("index"|"name", 우리 번호 목록). 섞여 있거나 둘 다 아니면 ValueError."""
    as_index = [_as_index(e, n) for e in ext_ids]
    as_name = [name_to_id.get(e) for e in ext_ids]
    all_index = all(v is not None for v in as_index)
    all_name = all(v is not None for v in as_name)
    if all_index and not all_name:
        fmt, ours = "index", as_index
    elif all_name and not all_index:
        fmt, ours = "name", as_name
    else:
        n_i = sum(v is not None for v in as_index)
        n_n = sum(v is not None for v in as_name)
        bad = [e for e, a, b in zip(ext_ids, as_index, as_name) if a is None and b is None][:5]
        raise ValueError(f"{what} 외부 id 형식을 판별할 수 없다: 전체 {len(ext_ids)}개 중 정수 번호형 {n_i}, "
                         f"이름형 {n_n} (섞여 있거나 둘 다 아님). 어느 쪽도 아닌 예: {bad}")
    if len(set(ours)) != len(ours):
        raise ValueError(f"{what} 외부 id가 우리 번호 하나에 여러 번 대응한다")
    return fmt, ours


def _match_inverse(leftover, base_ext, inverse, ctd_id):
    """X형: 남은 외부 관계 id를 '원래 관계 외부 id + 접미사'로 대응. 반환 (접미사, {외부 id: 우리 원래 번호})."""
    suffixes = AUTO_SUFFIXES if inverse == "auto" else (inverse,)
    for suf in suffixes:
        cand = {b + suf: r for b, r in base_ext.items()}
        if set(leftover) == set(cand):
            return suf, {e: cand[e] for e in leftover}
    ctd_ext = [b for b, r in base_ext.items() if r == ctd_id]  # 정수 번호형이면 "7"
    ctd_like = sorted(e for e in list(base_ext) + list(leftover) if "CtD" in e or any(c in e for c in ctd_ext))
    raise ValueError(f"역관계 이름을 찾지 못했다 (시도한 접미사 {list(suffixes)}). CtD가 들어간 관계 이름: {ctd_like}. "
                     "inverse='<접미사>'로 지정하라.")


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def id_map_hashes(dataset):
    """LibKGE 데이터 폴더의 번호표 파일 sha256: {"entity_ids_sha256", "relation_ids_sha256"}."""
    out = {}
    for key in ID_MAP_KEYS:
        name = dataset.config.get(f"dataset.files.{key}.filename")
        out[f"{key}_sha256"] = _file_sha256(Path(dataset.folder) / name)
    return out


def check_id_maps(checkpoint, dataset):
    """체크포인트 valid_trace에 남은 학습 때 번호표 sha256과 지금 데이터 폴더의 파일을 대조.

    반환: True(일치) / False(학습 때 기록이 없음: libkge_job 없이 학습했거나 첫 검증 전 체크포인트).
    다르면 ValueError (번호 순서가 다른 폴더 → 임베딩이 조용히 뒤섞이는 경우).
    """
    recorded = None
    for entry in reversed(checkpoint.get("valid_trace") or []):
        if all(f"{k}_sha256" in entry for k in ID_MAP_KEYS):
            recorded = {f"{k}_sha256": entry[f"{k}_sha256"] for k in ID_MAP_KEYS}
            break
    if recorded is None:
        return False
    now = id_map_hashes(dataset)
    bad = [k for k in recorded if recorded[k] != now[k]]
    if bad:
        raise ValueError(f"LibKGE 데이터 폴더 {dataset.folder}의 번호표가 학습 때와 다르다 ({bad}). "
                         "번호 순서가 다르면 임베딩이 다른 개체에 붙는다. 학습 때의 데이터 폴더를 쓰라")
    return True


def resolved_num_samples(config):
    """LibKGE가 실제로 쓰는 slot별 음성 수 (kge/util/sampler.py: s·o가 -1이면 서로 복사, p가 -1이면 0)."""
    ns = {k: int(config.get(f"negative_sampling.num_samples.{k}")) for k in ("s", "p", "o")}
    out = dict(ns)
    for slot, copy_from in (("s", "o"), ("p", None), ("o", "s")):
        if ns[slot] < 0:
            out[slot] = ns[copy_from] if copy_from is not None and ns[copy_from] > 0 else 0
    return out


def plan_sampling_problems(config, inverse_mode=None):
    """계획서 5·6절과 다른 학습 설정 목록 (역관계 방식, num_samples). inverse_mode를 모르면(학습 전) 모델 이름만 본다."""
    problems = []
    if config.get("model") == "reciprocal_relations_model" or inverse_mode == "R":
        problems.append("R형(reciprocal_relations_model): 역관계 트리플을 데이터에 넣지 않아 CtD_inv의 약물 대체 음성이 "
                        "num_samples.s개뿐이다 (계획서 5절은 역방향 트리플에도 tail 110). X형(역관계를 데이터에 넣고 "
                        "일반 모델)을 쓰라")
    elif inverse_mode is not None and inverse_mode != "X":
        problems.append(f"역관계 방식 {inverse_mode}: 계획서 5절은 역관계 트리플을 학습에 넣는다(X형)")
    ns = resolved_num_samples(config)
    if ns != PLAN_NUM_SAMPLES:
        problems.append(f"num_samples {ns} != 계획서 6절 {PLAN_NUM_SAMPLES} (head 3, tail 110, 관계 대체 없음)")
    return problems


def allow_nonplan_sampling(config):
    return config.exists(ALLOW_NONPLAN_KEY) and bool(config.get(ALLOW_NONPLAN_KEY))


class LibKGEModel:
    """LibKGE 모델을 평가 규약(num_relations / entity_representations / score_with / eval / train /
    training)에 맞춰 감싼다.

    - LibKGEModel(checkpoint_path, splits_dir, ...): 체크포인트 파일에서
    - LibKGEModel.from_model(kge_model, splits_dir, ...): 학습 중인 메모리 속 모델에서 (libkge_job.py)
    체크포인트에서 만든 경우 close()(또는 with 문)로 LibKGE 로그용 임시 폴더를 지운다.
    """

    def __init__(self, checkpoint_path, splits_dir, inverse="auto", device="cpu", dataset_dir=None):
        import tempfile
        import weakref

        from kge import Config, Dataset
        from kge.model import KgeModel
        from kge.util.io import load_checkpoint

        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        checkpoint = load_checkpoint(self.checkpoint_path, device=device)
        # create_from(use_tmp_log_folder=True)는 kge-* 임시 폴더를 만들고 지우지 않는다. 대신 우리가 만든
        # 임시 폴더를 로그 폴더로 쓰게 하고(use_tmp_log_folder=False → checkpoint["folder"]), close()에서 지운다.
        # 체크포인트 폴더에 kge.log/trace.yaml이 덧붙지 않게 하려는 것이기도 하다.
        self._tmp = tempfile.TemporaryDirectory(prefix="eval-libkge-")
        self._finalizer = weakref.finalize(self, self._tmp.cleanup)
        checkpoint["folder"] = self._tmp.name
        dataset = None
        if dataset_dir is not None:
            # KgeModel.create_from(checkpoint, dataset=...)는 주어진 데이터셋을 모델에 붙인다
            # (Dataset.create_from: "If a dataset is provided, only its meta data will be updated").
            dataset_dir = str(Path(dataset_dir).resolve())
            ds_config = Config.create_from(checkpoint)
            ds_config.log_folder = self._tmp.name
            dataset = Dataset.create(ds_config, preload_data=False, folder=dataset_dir)
        kge = KgeModel.create_from(checkpoint, dataset=dataset, use_tmp_log_folder=False)  # eval()까지 한다
        self.id_map_verified = check_id_maps(checkpoint, kge.dataset)
        self._setup(kge, splits_dir, inverse)
        self.device = device

    @classmethod
    def from_model(cls, kge_model, splits_dir, inverse="auto"):
        """학습 중인 LibKGE 모델(KgeModel)을 체크포인트 파일 없이 감싼다. 파라미터는 공유한다(복사 안 함)."""
        self = cls.__new__(cls)
        self.checkpoint_path = None
        self._tmp = None
        self._finalizer = None
        self.id_map_verified = None  # 메모리 속 모델: 학습 데이터 그대로 (대조 대상 없음)
        self._setup(kge_model, splits_dir, inverse)
        self.device = kge_model.config.get("job.device")
        return self

    def close(self):
        """체크포인트에서 만든 경우 임시 로그 폴더를 지운다. 그 뒤로는 데이터셋을 새로 읽을 수 없다."""
        if self._finalizer is not None:
            self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def _setup(self, kge, splits_dir, inverse):
        self.kge = kge
        config = kge.config
        self.libkge_model = config.get("model")
        if self.libkge_model == "reciprocal_relations_model":
            self.libkge_model = "reciprocal_relations_model(" + \
                config.get("reciprocal_relations_model.base_model.type") + ")"
        if kge.get_s_embedder() is not kge.get_o_embedder():
            raise NotImplementedError("주어·목적어 임베더가 다른 모델은 아직 지원하지 않는다")

        ds = kge.dataset
        self.libkge_dataset_folder = ds.folder

        # 개체
        name_to_id, self.n_entities = _our_entities(splits_dir)
        ent_ext = list(ds.entity_ids())
        self.entity_id_format, ours = detect_id_format(ent_ext, name_to_id, self.n_entities, "개체")
        self.lib_to_our_entity = np.array(ours, dtype=np.int64)  # LibKGE 번호 → 우리 번호
        present = set(ours)
        self.missing_entities = [i for i in range(self.n_entities) if i not in present]

        # 관계
        rel_to_id, n_rel = _our_relations(splits_dir)
        if n_rel != N_ORIGINAL_RELATIONS:
            raise ValueError(f"relations.tsv 관계 수 {n_rel} != {N_ORIGINAL_RELATIONS}")
        rel_ext = list(ds.relation_ids())
        self.inverse_suffix = None
        self.inverse_rule = None
        lib_rel_of = {}  # 우리 관계 번호(0~45) → LibKGE 관계 번호
        if config.get("model") == "reciprocal_relations_model":
            self.inverse_mode = "R"
            self.inverse_rule = "libkge_reciprocal"
            self.relation_id_format, ours_r = detect_id_format(rel_ext, rel_to_id, n_rel, "관계")
            if sorted(ours_r) != list(range(n_rel)):
                raise ValueError(f"R형인데 LibKGE 관계가 원래 관계 {n_rel}개와 다르다: {sorted(ours_r)}")
            for lib, r in enumerate(ours_r):
                lib_rel_of[r] = lib
                lib_rel_of[r + n_rel] = lib + ds.num_relations()
        elif all(_as_index(e, 2 * n_rel) is not None for e in rel_ext) and \
                any(_as_index(e, 2 * n_rel) >= n_rel for e in rel_ext):
            # 정수 번호형 X형: 0~45, 역관계 = 원래 번호 + 23 (src/train/dataset.py add_inverse_relations 규칙)
            self.relation_id_format = "index"
            ours_r = [int(e) for e in rel_ext]
            if sorted(ours_r) != list(range(2 * n_rel)):
                raise ValueError(f"정수 번호형 관계에 {n_rel} 이상 번호가 있는데 0~{2 * n_rel - 1} 전부가 아니다: "
                                 f"{sorted(ours_r)}")
            self.inverse_mode = "X"
            self.inverse_rule = f"offset+{n_rel}"
            lib_rel_of = {r: lib for lib, r in enumerate(ours_r)}
        else:
            base_idx = [i for i, e in enumerate(rel_ext)
                        if _as_index(e, n_rel) is not None or e in rel_to_id]
            self.relation_id_format, ours_r = detect_id_format([rel_ext[i] for i in base_idx], rel_to_id,
                                                               n_rel, "관계")
            if sorted(ours_r) != list(range(n_rel)):
                raise ValueError(f"LibKGE 원래 관계가 {n_rel}개 전부가 아니다: {sorted(ours_r)}")
            for i, r in zip(base_idx, ours_r):
                lib_rel_of[r] = i
            leftover = [e for i, e in enumerate(rel_ext) if i not in set(base_idx)]
            if leftover:
                self.inverse_mode = "X"
                base_ext = {rel_ext[i]: r for i, r in zip(base_idx, ours_r)}
                self.inverse_suffix, inv = _match_inverse(leftover, base_ext, inverse, rel_to_id["CtD"])
                self.inverse_rule = "suffix:" + self.inverse_suffix
                lib_index = {e: i for i, e in enumerate(rel_ext)}
                for e, r in inv.items():
                    lib_rel_of[r + n_rel] = lib_index[e]
            else:
                self.inverse_mode = "none"
        self.lib_rel_of = lib_rel_of
        self._num_relations = 2 * n_rel if self.inverse_mode in ("R", "X") else n_rel

    # 평가 규약 ------------------------------------------------------------
    @property
    def num_relations(self):
        return self._num_relations

    @property
    def training(self):
        return self.kge.training

    def train(self, mode=True):
        self.kge.train(mode)
        return self

    def eval(self):
        self.kge.eval()
        return self

    def entity_representations(self):
        import torch
        emb = self.kge.get_s_embedder().embed_all()
        out = torch.zeros((self.n_entities, emb.shape[1]), dtype=emb.dtype, device=emb.device)
        out[torch.as_tensor(self.lib_to_our_entity, device=emb.device)] = emb
        return out

    def score_with(self, h, rel_id, t):
        import torch
        if rel_id not in self.lib_rel_of:
            raise ValueError(f"관계 {rel_id}가 이 모델에 없다 (inverse_mode={self.inverse_mode})")
        idx = torch.tensor([self.lib_rel_of[rel_id]], dtype=torch.long, device=h.device)
        p = self.kge.get_p_embedder().embed(idx).expand(h.shape[0], -1)
        return self.kge.get_scorer().score_emb(h, p, t, combine="sp_")

    # 대조용 ----------------------------------------------------------------
    def train_triples_ours(self):
        """LibKGE 학습 split을 우리 번호로: (정방향 [n,3], 역관계 트리플을 정방향으로 뒤집은 것 [m,3])."""
        tr = self.kge.dataset.split("train").cpu().numpy().astype(np.int64)
        h, r, t = (self.lib_to_our_entity[tr[:, 0]], tr[:, 1], self.lib_to_our_entity[tr[:, 2]])
        # R형의 역관계 LibKGE 번호(원래 + 관계 수)는 데이터에 나오지 않으므로 대응표 하나로 충분하다
        our_rel = {lib: ours for ours, lib in self.lib_rel_of.items()}
        r_ours = np.array([our_rel[int(x)] for x in r], dtype=np.int64)
        fwd = r_ours < N_ORIGINAL_RELATIONS
        forward = np.stack([h[fwd], r_ours[fwd], t[fwd]], axis=1)
        flipped = np.stack([t[~fwd], r_ours[~fwd] - N_ORIGINAL_RELATIONS, h[~fwd]], axis=1)
        return forward, flipped

    def describe(self):
        return {"entity_id_format": self.entity_id_format, "relation_id_format": self.relation_id_format,
                "inverse_mode": self.inverse_mode, "inverse_suffix": self.inverse_suffix,
                "inverse_rule": self.inverse_rule,
                "num_relations": self.num_relations, "libkge_model": self.libkge_model,
                "n_missing_entities": len(self.missing_entities), "id_map_verified": self.id_map_verified}


def _triple_set(arr):
    return set(map(tuple, np.asarray(arr).tolist()))


def check_against_split(wrapper, splits_dir, fold, condition):
    """모델이 그 조건·fold의 학습 그래프로 학습됐는지 대조. 어긋나면 ValueError."""
    root = Path(splits_dir)
    fd = root / f"fold{fold}"
    variant = adapter.graph_variant(splits_dir, condition)
    ours = _triple_set([list(map(int, r)) for r in ranking.read_tsv(fd / variant / "train.tsv")])
    forward, flipped = wrapper.train_triples_ours()
    problems = []

    fset = _triple_set(forward)
    if len(fset) != len(forward):
        problems.append(f"LibKGE 학습 정방향 트리플에 중복 {len(forward) - len(fset)}개")
    if fset != ours:
        problems.append(f"정방향 학습 트리플이 {condition}({variant}/train.tsv)와 다르다: "
                        f"LibKGE에만 {len(fset - ours)}개, train.tsv에만 {len(ours - fset)}개")
    if wrapper.inverse_mode == "X":
        iset = _triple_set(flipped)
        if iset != ours or len(iset) != len(flipped):
            problems.append(f"역관계 트리플을 뒤집은 것이 train.tsv와 다르다: LibKGE에만 {len(iset - ours)}개, "
                            f"train.tsv에만 {len(ours - iset)}개, 중복 {len(flipped) - len(iset)}개")
    elif len(flipped):
        problems.append(f"{wrapper.inverse_mode}형인데 학습 데이터에 역관계 트리플이 {len(flipped)}개 있다")

    # valid/test CtD 쌍이 학습 데이터에 (어떤 관계로든, 어느 방향으로든) 없는지
    held = set(ranking.read_pairs(fd / "valid.tsv")) | set(ranking.read_pairs(fd / "test.tsv"))
    held |= {(d, c) for c, d in held}
    pairs = {(h, t) for h, _r, t in fset} | {(t, h) for h, _r, t in _triple_set(flipped)}
    leaked = sorted(pairs & held)
    if leaked:
        problems.append(f"학습 데이터에 이 fold의 valid/test CtD 쌍이 {len(leaked)}개 있다 (예: {leaked[:3]})")

    # LibKGE 자체 검증(early stopping)에 test 쌍이 들어가면 튜닝 누수
    lib_valid = wrapper.kge.dataset.split("valid").cpu().numpy().astype(np.int64)
    test_pairs = set(ranking.read_pairs(fd / "test.tsv"))
    vpairs = {(int(wrapper.lib_to_our_entity[h]), int(wrapper.lib_to_our_entity[t])) for h, _r, t in lib_valid}
    vpairs |= {(t, h) for h, t in vpairs}
    if vpairs & test_pairs:
        problems.append(f"LibKGE valid split에 이 fold의 test CtD 쌍이 {len(vpairs & test_pairs)}개 있다")

    # LibKGE 데이터에 없는 개체는 모두 그 조건 학습 그래프의 고립 개체여야 한다
    connected = ranking.read_ids(fd / variant / "neg_pool_U.txt")
    not_isolated = sorted(set(wrapper.missing_entities) & connected)
    if not_isolated:
        problems.append(f"LibKGE 데이터에 없는데 {variant} 학습 그래프에 연결된 개체 {len(not_isolated)}개 "
                        f"(예: {not_isolated[:3]})")

    if problems:
        raise ValueError(f"체크포인트가 fold{fold} 조건 {condition}의 학습 그래프와 맞지 않는다:\n- " +
                         "\n- ".join(problems))
    out = wrapper.describe()
    out.update({"fold": fold, "condition": condition, "graph_variant": variant,
                "n_train_triples": int(len(forward) + len(flipped)), "n_train_forward": int(len(forward)),
                "n_train_inverse": int(len(flipped))})
    return out


_sha256 = _file_sha256

PURE_UNIFORM_CONDITIONS = ("A", "B")


def check_sampling(wrapper, splits_dir, fold, condition):
    """체크포인트 학습 설정의 음성 샘플링이 조건과 맞는지 대조.

    - 순정 LibKGE uniform(train.type=negative_sampling, TrainingJobNegativeSampling, sampling_type=uniform)은
      데이터셋의 모든 개체에서 균등하게 뽑는다(kge/util/sampler.py KgeUniformSampler: torch.randint).
      → 조건 A/B만 가능하고, LibKGE 데이터셋 개체 집합 == 그 조건의 neg_pool_U.txt 여야 한다. 아니면 ValueError.
    - A_prime/C/D + 순정 uniform → ValueError (순정 샘플러로는 만들 수 없다).
    - train.type이 negative_sampling이 아니면(KvsAll, 1vsAll 등) ValueError (계획서 2×2 설계의 전제).
    - 학습 중 음성 필터링이 켜져 있으면 ValueError (계획서 6절). 학습 설정에 user.allow_negative_filtering: true가
      있을 때만 경고로 낮추고 결과에 기록한다.
    - 역관계 방식이 X형이 아니거나(R형 등, 계획서 5절) num_samples가 head 3 / tail 110 / 관계 0이 아니면
      (계획서 6절, LibKGE 기본값 o=-1은 s와 같아진다) ValueError. user.allow_nonplan_sampling: true면 경고로 낮추고
      sampling_verified=False, 이유는 nonplan_sampling에 남긴다.
    - negative_sampling이지만 순정 uniform이 아닌 설정(커스텀 학습 job, frequency 등)은 팀 규약이 없으므로
      경고와 함께 기록만, sampling_verified=False.
    - 반환값의 sampling_signature(train_type, 역관계 방식, num_samples, filtering)는 aggregate가 조건 간에 같은지 본다.
    """
    import warnings

    config = wrapper.kge.config
    ns_block = config.get("negative_sampling")
    train_type = config.get("train.type")
    try:
        train_class = config.get_default(f"{train_type}.class_name")
    except KeyError:
        train_class = None
    pure = (train_type == "negative_sampling" and train_class == "TrainingJobNegativeSampling"
            and config.get("negative_sampling.sampling_type") == "uniform")
    filtering = {k: config.get(f"negative_sampling.filtering.{k}") for k in ("s", "p", "o")}
    allow_filtering = bool(config.get("user.allow_negative_filtering")) \
        if config.exists("user.allow_negative_filtering") else False
    out = {"train_type": train_type, "train_class": train_class, "pure_uniform": pure,
           "negative_sampling": ns_block, "filtering_off": not any(filtering.values()),
           "allow_negative_filtering": allow_filtering,
           "sampling_signature": {"train_type": train_type, "inverse_mode": wrapper.inverse_mode,
                                  "num_samples": resolved_num_samples(config),
                                  "filtering": {k: bool(v) for k, v in filtering.items()}}}
    if train_type != "negative_sampling":
        raise ValueError(f"train.type={train_type}: 계획서 2×2 설계는 negative sampling 전제, "
                         "train.type: negative_sampling 필요")
    if not out["filtering_off"]:
        msg = f"학습 중 음성 필터링이 켜져 있다 {filtering} (계획서 6절: 학습 중 음성 필터링은 하지 않는다)"
        if not allow_filtering:
            raise ValueError(msg + ". 의도한 것이면 학습 설정 user.allow_negative_filtering: true")
        warnings.warn(msg + " — user.allow_negative_filtering: true라 경고만 한다")

    problems = plan_sampling_problems(config, wrapper.inverse_mode)
    out["nonplan_sampling"] = problems
    out["allow_nonplan_sampling"] = allow_nonplan_sampling(config)
    if problems:
        msg = "음성 샘플링 설정이 계획서와 다르다:\n- " + "\n- ".join(problems)
        if not out["allow_nonplan_sampling"]:
            raise ValueError(msg + f"\n의도한 것(예: 빠른 테스트)이면 학습 설정 {ALLOW_NONPLAN_KEY}: true "
                             "(결과는 sampling_verified=false로 남고 집계 보고서에 경고가 나온다)")
        warnings.warn(msg + f" — {ALLOW_NONPLAN_KEY}: true라 경고만 한다 (sampling_verified=False)")

    if not pure:
        warnings.warn(f"순정 LibKGE uniform이 아니다 (train.type={train_type}, class={train_class}, "
                      f"sampling_type={config.get('negative_sampling.sampling_type')}). "
                      "커스텀 샘플러 규약이 없어 설정만 기록한다 (sampling_verified=False)")
        out["sampling_verified"] = False
        return out

    if condition not in PURE_UNIFORM_CONDITIONS:
        raise ValueError(f"조건 {condition}: 순정 LibKGE 샘플러로는 이 조건을 만들 수 없다, 커스텀 샘플러 필요 "
                         "(순정 uniform은 데이터셋의 모든 개체에서 오답을 뽑는다)")
    variant = adapter.graph_variant(splits_dir, condition)
    pool = ranking.read_ids(Path(splits_dir) / f"fold{fold}" / variant / "neg_pool_U.txt")
    ents = set(wrapper.lib_to_our_entity.tolist())
    if ents != pool:
        extra, lack = sorted(ents - pool), sorted(pool - ents)
        raise ValueError(
            f"순정 uniform은 LibKGE 데이터셋의 모든 개체를 오답으로 뽑는데, 그 개체 집합이 조건 {condition}의 "
            f"{variant}/neg_pool_U.txt와 다르다: 데이터셋에만 {len(extra)}개(예: {extra[:3]}; 그 조건 학습 그래프의 "
            f"고립 노드나 다른 그래프 노드가 오답으로 뽑혔다는 뜻), neg_pool_U에만 {len(lack)}개(예: {lack[:3]})")
    out["sampling_verified"] = not problems
    out["n_negative_pool"] = len(pool)
    return out


def evaluate_checkpoint(checkpoint_path, model_name, splits_dir, fold, condition, seed, split, out_dir,
                        direction="inverse", overwrite=False, inverse="auto", device="cpu", dataset_dir=None):
    """check_against_split·check_sampling을 통과한 뒤 run_eval.evaluate_model.
    meta.json에 체크포인트 정보, negative_sampling 블록, sampling_verified, sampling_signature,
    id_map_verified(번호표 대조)를 덧붙인다."""
    with LibKGEModel(checkpoint_path, splits_dir, inverse=inverse, device=device, dataset_dir=dataset_dir) as wrapper:
        check = check_against_split(wrapper, splits_dir, fold, condition)
        sampling = check_sampling(wrapper, splits_dir, fold, condition)
        extra = {"checkpoint_path": wrapper.checkpoint_path,
                 "checkpoint_sha256": _sha256(wrapper.checkpoint_path),
                 "libkge_model": wrapper.libkge_model,
                 "libkge_check": check,
                 "negative_sampling": sampling["negative_sampling"],
                 "sampling_verified": sampling["sampling_verified"],
                 "sampling_signature": sampling["sampling_signature"],
                 "id_map_verified": wrapper.id_map_verified,
                 "sampling_check": {k: v for k, v in sampling.items()
                                    if k not in ("negative_sampling", "sampling_signature")}}
        return run_eval.evaluate_model(wrapper, model_name, splits_dir, fold, condition, seed, split, out_dir,
                                       direction=direction, overwrite=overwrite, extra_meta=extra)
