"""테스트 도우미(_libkge_data.run_parallel)의 자식 프로세스 정리 확인. kge 없이 돈다."""
import os
import subprocess
import sys

import pytest

import _libkge_data as _data


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # 좀비는 이미 끝난 것으로 본다
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(out) and not out.startswith("Z")


def test_run_parallel_ok(tmp_path):
    codes = _data.run_parallel({"a": ([sys.executable, "-c", "print(1)"], tmp_path / "a.log"),
                                "b": ([sys.executable, "-c", "raise SystemExit(3)"], tmp_path / "b.log")},
                               cwd=tmp_path, timeout=60)
    assert codes == {"a": 0, "b": 3}


def test_run_parallel_timeout_kills_children(tmp_path):
    # 자식이 손자 프로세스를 띄우고 오래 자는 경우: 시간 초과 → 둘 다 종료돼야 한다
    pidfile = tmp_path / "grandchild.pid"
    script = ("import subprocess, sys, time; "
              f"g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
              f"open(r'{pidfile}', 'w').write(str(g.pid)); time.sleep(120)")
    with pytest.raises(subprocess.TimeoutExpired):
        _data.run_parallel({"slow": ([sys.executable, "-c", script], tmp_path / "slow.log")},
                           cwd=tmp_path, timeout=3)
    grandchild = int(pidfile.read_text())
    import time
    for _ in range(50):
        if not _alive(grandchild):
            break
        time.sleep(0.1)
    assert not _alive(grandchild)
