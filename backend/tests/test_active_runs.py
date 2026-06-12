from __future__ import annotations

import io

from ml_factory.orchestration.runtime import ActiveRunRegistry


def fp(statement: str = "predict churn", target: str | None = None, content: bytes = b"a,b\n1,2\n", name: str = "data.csv") -> str:
    return ActiveRunRegistry.fingerprint(statement, target, [(name, io.BytesIO(content))])


def test_fingerprint_is_stable_and_normalized():
    assert fp() == fp()
    assert fp("  Predict CHURN  ") == fp("predict churn")  # whitespace/case insensitive
    assert fp(target="Churn") == fp(target=" churn ")


def test_fingerprint_changes_with_any_input():
    base = fp()
    assert fp("predict revenue") != base
    assert fp(target="churn") != base
    assert fp(content=b"a,b\n9,9\n") != base
    assert fp(name="other.csv") != base


def test_fingerprint_rewinds_file_handles():
    handle = io.BytesIO(b"a,b\n1,2\n")
    first = ActiveRunRegistry.fingerprint("predict churn", None, [("data.csv", handle)])
    # the handle must be readable again afterwards (the endpoint copies it to disk next)
    assert handle.read() == b"a,b\n1,2\n"
    handle.seek(0)
    assert ActiveRunRegistry.fingerprint("predict churn", None, [("data.csv", handle)]) == first


def test_register_lookup_release_lifecycle():
    registry = ActiveRunRegistry()
    key = fp()
    assert registry.lookup(key) is None

    registry.register(key, "run-1")
    active = registry.lookup(key)
    assert active is not None
    assert active.run_id == "run-1"
    assert active.elapsed_seconds >= 0.0

    registry.release("run-1")
    assert registry.lookup(key) is None


def test_release_unknown_run_is_a_noop():
    registry = ActiveRunRegistry()
    registry.register(fp(), "run-1")
    registry.release("never-registered")
    assert registry.lookup(fp()) is not None


def test_different_work_can_run_concurrently():
    registry = ActiveRunRegistry()
    registry.register(fp("predict churn"), "run-1")
    assert registry.lookup(fp("predict revenue")) is None  # not blocked
    registry.register(fp("predict revenue"), "run-2")
    registry.release("run-1")
    assert registry.lookup(fp("predict churn")) is None
    assert registry.lookup(fp("predict revenue")).run_id == "run-2"
