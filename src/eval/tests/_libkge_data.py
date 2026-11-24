"""LibKGE 테스트용 공용 도우미: splits로 LibKGE 데이터셋 만들기, 설정 쓰기, 학습 안 한 모델 만들기.
(test_libkge_adapter.py, test_libkge_job.py에서 쓴다. 테스트 파일이 아니다.)
"""
import random
import subprocess
import sys
import tempfile
from pathlib import Path

EVAL = Path(__file__).resolve().parents[1]
REPO = EVAL.parents[1]
SPLITS = REPO / "splits"
N_REL = 23
sys.path.insert(0, str(EVAL))
import ranking  # noqa: E402


def rows(path):
    return [list(map(int, r)) for r in ranking.read_tsv(path)]


def build_dataset(out, fmt, with_inverse, extra_train=(), seed=0, fold=1, variant="keep",
                  all_entities=False, inverse_naming="suffix", ctd_only=False):
    """splits → LibKGE 데이터 폴더 (dataset.yaml은 src/replication/make_dataset_yaml.py로 만든다).

    fmt: 외부 id 형식 "index"(우리 정수 번호) | "name"
    with_inverse: 역관계를 별도 관계로 데이터에 넣는다(X형). inverse_naming: "suffix"(<이름>_inv) | "offset"(번호+23)
    all_entities: 학습 그래프에 안 나오는(고립) 개체까지 entity_ids에 넣는다
    ctd_only: 학습 데이터를 CtD만으로 (학습 그래프 대조를 하지 않는 빠른 테스트용)
    LibKGE 내부 번호 순서는 seed로 우리 번호와 다르게 섞는다.
    """
    out = Path(out)
    out.mkdir(parents=True)
    fd = SPLITS / f"fold{fold}"
    train = rows(fd / variant / "train.tsv")
    if ctd_only:
        train = [t for t in train if t[1] == 7]
    train = train + [list(t) for t in extra_train]
    ent_name = {int(i): n for i, n, _k in ranking.read_tsv(SPLITS / "entities.tsv")}
    rel_name = {int(i): n for i, n in ranking.read_tsv(SPLITS / "relations.tsv")}

    ents = {x for h, _r, t in train for x in (h, t)}
    if ctd_only:  # CtD만 학습하면 valid/test 약물·질병이 빠질 수 있다
        ents |= {x for f in ("valid.tsv", "test.tsv") for h, _r, t in rows(fd / f) for x in (h, t)}
    ents = sorted(ent_name) if all_entities else sorted(ents)
    rels = list(range(N_REL)) + (list(range(N_REL, 2 * N_REL)) if with_inverse else [])
    rng = random.Random(seed)
    rng.shuffle(ents)
    rng.shuffle(rels)
    assert ents != sorted(ents)  # 일부러 다른 순서
    e2l = {e: i for i, e in enumerate(ents)}
    r2l = {r: i for i, r in enumerate(rels)}

    def ext_e(e):
        return str(e) if fmt == "index" else ent_name[e]

    def ext_r(r):
        if fmt == "index" and inverse_naming == "offset":
            return str(r)
        base = r % N_REL
        b = str(base) if fmt == "index" else rel_name[base]
        return b if r < N_REL else b + "_inv"

    with open(out / "entity_ids.del", "w", encoding="utf-8") as f:
        f.writelines(f"{i}\t{ext_e(e)}\n" for i, e in enumerate(ents))
    with open(out / "relation_ids.del", "w", encoding="utf-8") as f:
        f.writelines(f"{i}\t{ext_r(r)}\n" for i, r in enumerate(rels))

    def write(name, trs):
        with open(out / name, "w", encoding="utf-8") as f:
            f.writelines(f"{e2l[h]}\t{r2l[r]}\t{e2l[t]}\n" for h, r, t in trs)

    if with_inverse:
        train = train + [[t, r + N_REL, h] for h, r, t in train]
    write("train.del", train)
    write("valid.del", rows(fd / "valid.tsv"))
    write("test.del", rows(fd / "test.tsv"))
    subprocess.run([sys.executable, str(REPO / "src" / "replication" / "make_dataset_yaml.py"), str(out)],
                   check=True, capture_output=True)  # 수정 금지 스크립트, 호출만
    return out


def model_lines(reciprocal):
    return ("model: reciprocal_relations_model\nreciprocal_relations_model.base_model.type: distmult\n"
            if reciprocal else "model: distmult\n")


ALLOW_NONPLAN_LINE = "user: {allow_nonplan_sampling: true}\n"  # 빠른 테스트용 (계획서 밖 샘플링, verified=False)


def base_config(dataset_dir, reciprocal, epochs, batch_size=4096, lr=0.5, dim=32, num_samples=10):
    """작은 DistMult 학습 설정 (cpu, seed 고정, LibKGE pickle 끔).

    기본 num_samples=10(s·o 모두)과 R형은 계획서 밖이다 (빠른 테스트용). 이 설정을 쓰는 학습은
    user.allow_nonplan_sampling: true가 있어야 평가·검증 대조를 통과한다(ALLOW_NONPLAN_LINE 또는 user 블록).
    num_samples="plan"이면 계획서 6절 값(s 3, p 0, o 110)."""
    ns = "{s: 3, p: 0, o: 110}" if num_samples == "plan" else f"{{s: {num_samples}, o: {num_samples}}}"
    return ("job.type: train\njob.device: cpu\n"
            f"dataset.name: {dataset_dir}\n"  # 절대경로: os.path.join(kge/data, name)이 그대로 이 경로가 된다
            "dataset.pickle: False\n" + model_lines(reciprocal) +
            "random_seed: {default: 0, python: 0, torch: 0, numpy: 0}\n"
            f"train: {{type: negative_sampling, max_epochs: {epochs}, batch_size: {batch_size}, "
            f"optimizer: {{default: {{type: Adagrad, args: {{lr: {lr}}}}}}}}}\n"
            f"negative_sampling: {{num_samples: {ns}}}\n"
            f"lookup_embedder: {{dim: {dim}}}\n")


def untrained_model(dataset_dir, model="distmult", dim=8, allow_nonplan=True, **options):
    """학습 안 한 LibKGE 모델을 프로세스 안에서 바로 만든다 (체크포인트 없이, 빠름).

    allow_nonplan=True(기본)면 user.allow_nonplan_sampling: true를 넣는다 (LibKGE 기본 num_samples는 계획서 밖)."""
    from kge import Config, Dataset
    from kge.model import KgeModel

    c = Config()
    c.folder = tempfile.mkdtemp(prefix="eval-test-kge-")
    c.log_folder = c.folder
    opts = {"model": model, "job": {"device": "cpu"}, "dataset": {"name": str(dataset_dir), "pickle": False},
            "train": {"type": "negative_sampling"},  # LibKGE 기본값은 KvsAll (순정 uniform 아님)
            "lookup_embedder": {"dim": dim}, "random_seed": {"default": 0}}
    if model == "reciprocal_relations_model":
        opts["reciprocal_relations_model"] = {"base_model": {"type": "distmult"}}
    user = dict(options.pop("user", {}))
    if allow_nonplan:
        user.setdefault("allow_nonplan_sampling", True)
    if user:
        opts["user"] = user
    opts.update(options)
    c.load_options(opts)
    ds = Dataset.create(c, preload_data=False)
    return KgeModel.create(c, ds)


def run_parallel(cmds, cwd, env=None, timeout=900):
    """명령 여러 개를 동시에 띄우고 모두 끝날 때까지(전체 timeout 초 안에) 기다린다.

    cmds: {이름: (명령 인자 목록, 로그 파일)}. 반환: {이름: 종료 코드}.
    예외·시간 초과(subprocess.TimeoutExpired)가 나면 아직 살아 있는 자식은 프로세스 그룹째
    종료(SIGTERM → 10초 뒤 SIGKILL)하고 예외를 그대로 올린다. 고아 프로세스를 남기지 않는다.
    """
    import os
    import signal
    import time

    procs, logs = {}, []
    deadline = time.monotonic() + timeout
    try:
        for name, (args, log_path) in cmds.items():
            log = open(log_path, "w")
            logs.append(log)
            procs[name] = subprocess.Popen(args, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)  # 손자 프로세스까지 그룹째 정리
        codes = {}
        for name, p in procs.items():
            codes[name] = p.wait(timeout=max(0.1, deadline - time.monotonic()))
        return codes
    finally:
        for p in procs.values():
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                    p.wait(timeout=10)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    p.wait()
        for log in logs:
            log.close()


def run_kge_parallel(jobs, cwd, env=None, timeout=900):
    """`kge start`를 동시에 띄운다. jobs: {이름: (설정 파일, 출력 폴더, 로그 파일)}. run_parallel 참고."""
    cmds = {name: ([sys.executable, "-m", "kge.cli", "start", str(cfg), "--folder", str(folder)], log)
            for name, (cfg, folder, log) in jobs.items()}
    return run_parallel(cmds, cwd=cwd, env=env, timeout=timeout)
