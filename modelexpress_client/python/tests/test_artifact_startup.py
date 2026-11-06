# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native SGLang startup gates artifacts unless HTTP is explicitly selected."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from modelexpress.engines import startup
from modelexpress.engines.sglang import artifacts, startup as sglang_startup
from modelexpress.metadata import artifact_lifecycle
from modelexpress.metadata.artifact_transfer import ArtifactCacheRoot


@pytest.fixture(autouse=True)
def isolate_startup(monkeypatch):
    monkeypatch.setenv("MX_ARTIFACT_TRANSFER", "1")
    monkeypatch.delenv("MX_ARTIFACT_READY_URL", raising=False)
    monkeypatch.delenv("MX_DISABLE_PATCHES", raising=False)
    monkeypatch.setattr(sglang_startup, "gate", startup.StartupGate())
    monkeypatch.setattr(sglang_startup, "_registered", False)


@pytest.mark.parametrize("configured", [None, "", " ", "\t\n"])
def test_blank_url_defaults_to_startup_gate(configured, monkeypatch, tmp_path):
    if configured is not None:
        monkeypatch.setenv("MX_ARTIFACT_READY_URL", configured)
    sglang_startup.gate.prepare()
    root = tmp_path / "cache"
    root.mkdir()
    (root / "kernel.so").write_bytes(b"compiled")
    clock = [100.0]
    monkeypatch.setattr(artifact_lifecycle.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        artifacts, "_sglang_health_ready", lambda *args: pytest.fail("HTTP probe")
    )
    ready = artifacts._sglang_artifact_ready_fn(
        (ArtifactCacheRoot("primary", root, root),)
    )
    assert not ready()
    clock[0] += 100
    assert not ready()
    sglang_startup.gate.complete(lambda: None)
    assert not ready()
    clock[0] += artifact_lifecycle.CACHE_SETTLE_SECS
    assert ready()
    (root / "kernel.so").write_bytes(b"new compilation")
    assert not ready()


def test_explicit_url_overrides_completed_startup(monkeypatch):
    sglang_startup.gate.prepare()
    sglang_startup.gate.complete(lambda: None)
    monkeypatch.setenv("MX_ARTIFACT_READY_URL", "http://custom/ready")
    calls = []
    monkeypatch.setattr(
        artifacts, "_sglang_health_ready", lambda ctx: calls.append(ctx) or False
    )
    ctx = object()
    assert not artifacts._sglang_artifact_ready_fn((), ctx=ctx)()
    assert calls == [ctx]


@pytest.mark.parametrize("fails", [False, True])
def test_sglang_registration_uses_native_hook_registry(monkeypatch, fails):
    hooks = []
    registry = ModuleType("sglang.srt.plugins.hook_registry")
    registry.HookType = SimpleNamespace(AROUND="around")
    registry.HookRegistry = SimpleNamespace(
        register=lambda *a, **kw: hooks.append((a, kw))
    )
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    synchronized = []
    monkeypatch.setattr(
        sglang_startup, "_synchronize", lambda: synchronized.append(True)
    )
    sglang_startup.register_startup_hook()
    sglang_startup.register_startup_hook()
    assert len(hooks) == 1
    (target, hook), options = hooks[0]
    assert target == "sglang.srt.managers.scheduler.Scheduler.__init__"
    assert options == {"hook_type": "around"}

    def initialize(self):
        assert sglang_startup.gate.available
        assert not sglang_startup.gate.is_ready()
        if fails:
            raise RuntimeError("startup failed")

    if fails:
        with pytest.raises(RuntimeError, match="startup failed"):
            hook(initialize, object())
        assert not synchronized
        assert not sglang_startup.gate.is_ready()
    else:
        hook(initialize, object())
        assert synchronized == [True]
        assert sglang_startup.gate.is_ready()


def test_explicit_url_bypasses_native_hook(monkeypatch):
    monkeypatch.setenv("MX_ARTIFACT_READY_URL", "http://custom/ready")
    sglang_startup.register_startup_hook()
    assert not sglang_startup.gate.available


def test_missing_signal_never_falls_back_to_http(monkeypatch):
    sglang_startup.gate.prepare()
    monkeypatch.setattr(
        artifacts, "_sglang_health_ready", lambda *args: pytest.fail("HTTP")
    )
    assert not artifacts._sglang_artifact_ready_fn(())()


def test_failed_synchronization_keeps_gate_closed():
    sglang_startup.gate.prepare()

    def fail():
        raise RuntimeError("rank did not finish startup")

    sglang_startup.gate.complete(fail)
    assert not sglang_startup.gate.is_ready()
