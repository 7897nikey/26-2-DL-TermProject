"""LibKGE 학습 중 검증 job: 계획서 기준(valid E1 micro MRR)으로 early stopping·최고 체크포인트를 고르게 한다.

원논문 MyJob(eval.type: MyJob, 양방향 평균 mrr_avg_val)과 같은 자리(eval.type)에 들어간다.
매 검증마다 학습 중인 모델을 libkge_adapter.LibKGEModel.from_model로 감싸 run_eval.validate를 부른다.
→ trace의 e1_mrr_micro_valid == 같은 에폭 체크포인트를 run_eval.validate로 따로 계산한 값.
LibKGE 자체 entity ranking은 돌리지 않는다.

사용법은 src/eval/libkge/plan_valid.yaml 맨 위 주석. LibKGE 소스는 고치지 않는다:
LibKGE는 eval.type의 `<type>.class_name`을 config의 modules 목록에서 찾고(kge/job/eval.py,
kge/misc.py init_from), import한 yaml은 modules의 모듈 파일 폴더에서 찾는다(kge/config.py _import).
그래서 PYTHONPATH에 src/eval을 넣고 modules: [libkge_job]으로 붙인다.

job은 생성될 때(학습 시작 전) 계획서 3절 설정(2 epoch마다 검증, patience 3, 지표 이름 등)을 검사하고,
첫 검증 때 check_against_split·check_sampling을 부른다. 어긋나면 예외 → LibKGE 학습이 멈춘다.
"""
import sys
from pathlib import Path

import torch
from kge.job import EvaluationJob

sys.path.insert(0, str(Path(__file__).resolve().parent))
import libkge_adapter  # noqa: E402
import run_eval  # noqa: E402

METRIC = "e1_mrr_micro_valid"
PLAN_EVERY = 2      # 계획서 3절
PLAN_PATIENCE = 3   # 계획서 3절
JOB_KEY = "plan_e1_valid"

REQUIRED_LINES = f"""\
eval.type: {JOB_KEY}
valid.split: valid
valid.metric: {METRIC}
valid.metric_max: true
valid.every: {PLAN_EVERY}
valid.last: false
valid.early_stopping.patience: {PLAN_PATIENCE}
valid.early_stopping.threshold.metric_value: 0.0"""


def check_plan_config(config):
    """계획서 3절 검증 설정과 다르면 ValueError (팀 설정에 넣을 줄을 메시지에 보여 준다)."""
    expect = {"eval.type": JOB_KEY, "valid.split": "valid", "valid.metric": METRIC, "valid.metric_max": True,
              "valid.every": PLAN_EVERY, "valid.early_stopping.patience": PLAN_PATIENCE,
              "valid.early_stopping.threshold.metric_value": 0.0}
    bad = {k: config.get(k) for k, v in expect.items() if config.get(k) != v}
    # valid.last=True면 max_epochs가 2의 배수가 아닐 때 계획 밖의 검증이 한 번 더 돈다
    if config.get("valid.last") and config.get("train.max_epochs") % PLAN_EVERY != 0:
        bad["valid.last"] = True
    if bad:
        raise ValueError(f"계획서 3절 검증 설정과 다르다: {bad}\n설정에 다음 줄을 넣어라:\n{REQUIRED_LINES}")
    # 학습 시작 전에 막을 수 있는 샘플링 조건 (첫 검증 때 libkge_adapter.check_sampling이 다시 확인한다)
    if config.get("train.type") != "negative_sampling":
        raise ValueError(f"train.type={config.get('train.type')}: 계획서 2×2 설계는 negative sampling 전제, "
                         "train.type: negative_sampling 필요")
    filtering = {k: config.get(f"negative_sampling.filtering.{k}") for k in ("s", "p", "o")}
    allow = config.exists("user.allow_negative_filtering") and bool(config.get("user.allow_negative_filtering"))
    if any(filtering.values()) and not allow:
        raise ValueError(f"학습 중 음성 필터링이 켜져 있다 {filtering} (계획서 6절: 학습 중 음성 필터링은 하지 않는다). "
                         "의도한 것이면 user.allow_negative_filtering: true")
    for k in ("splits_dir", "fold", "condition"):
        if not config.exists(f"user.{k}"):
            raise ValueError(f"user.{k}가 없다. 설정의 user 블록에 splits_dir, fold, condition을 넣어라")


class PlanE1ValidJob(EvaluationJob):
    """valid E1 micro MRR (run_eval.validate)을 LibKGE 검증 지표로 기록하는 평가 job."""

    def __init__(self, config, dataset, parent_job, model):
        super().__init__(config, dataset, parent_job, model)
        check_plan_config(config)
        if self.eval_split != "valid":
            raise ValueError(f"{JOB_KEY}는 학습 중 검증(valid) 전용이다 (eval.split={self.eval_split}). "
                             "시험 평가는 libkge_adapter.evaluate_checkpoint로 한다")
        self.splits_dir = str(Path(config.get("user.splits_dir")).resolve())
        self.fold = int(config.get("user.fold"))
        self.condition = str(config.get("user.condition"))
        self.inverse = config.get("user.inverse") if config.exists("user.inverse") else "auto"
        self.plan_checks = None

    def _first_checks(self, wrapper):
        split = libkge_adapter.check_against_split(wrapper, self.splits_dir, self.fold, self.condition)
        sampling = libkge_adapter.check_sampling(wrapper, self.splits_dir, self.fold, self.condition)
        self.plan_checks = {"split": split, "sampling_verified": sampling["sampling_verified"]}
        self.config.log(f"{JOB_KEY}: 학습 그래프·샘플링 대조 통과 {self.plan_checks}")

    @torch.no_grad()
    def _evaluate(self):
        for f in self.pre_epoch_hooks:
            f(self)
        wrapper = libkge_adapter.LibKGEModel.from_model(self.model, self.splits_dir, inverse=self.inverse)
        if self.plan_checks is None:
            self._first_checks(wrapper)  # 실패하면 예외 → 학습 중단
        score, summary = run_eval.validate(wrapper, self.splits_dir, self.fold, self.condition)
        self.current_trace["epoch"] = dict(
            type=JOB_KEY, scope="epoch", split=self.eval_split, epoch=self.epoch,
            batches=1, size=summary["E1"]["n"], event="eval_completed",
            **{METRIC: score,
               "e1_mrr_macro_valid": summary["E1"]["mrr_macro"],
               "e2_mrr_micro_valid": summary["E2"]["mrr_micro"],
               "e3_mrr_micro_valid": summary["E3"]["mrr_micro"],
               "e1_n_valid": summary["E1"]["n"],
               "sampling_verified": self.plan_checks["sampling_verified"]})
