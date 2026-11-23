"""src/eval 테스트 공용 설정: slow 표시.

@pytest.mark.slow 테스트(계획서 설정 그대로의 LibKGE 학습 등, 수 분)는 기본 실행에서 skip한다.
돌리려면 --run-slow 옵션 또는 환경변수 EVAL_RUN_SLOW=1.
"""
import os

import pytest


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", default=False, help="@pytest.mark.slow 테스트도 실행")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: 수 분 걸리는 테스트 (--run-slow 또는 EVAL_RUN_SLOW=1일 때만)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow") or os.environ.get("EVAL_RUN_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="slow: --run-slow 또는 EVAL_RUN_SLOW=1로 실행")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
