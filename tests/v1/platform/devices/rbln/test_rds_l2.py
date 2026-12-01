# SPDX-License-Identifier: Apache-2.0
"""RDS L2 round trip between a real engine worker and a separate MP server."""

# Standard
from contextlib import nullcontext
from multiprocessing import get_context
from uuid import uuid4
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.client.worker_transfer import EngineDrivenTransferContext
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.plugin_l2_adapter import PluginL2AdapterConfig
from lmcache.v1.memory_management import MemoryObjMetadata, TensorMemoryObj
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.transport.server_factory import create_request_server


def _key():
    return IPCCacheServerKey.from_token_ids(
        "rds-test", 1, 0, [1] * 16, start=0, end=16, request_id="rds"
    )


def _serve(pipe, port, shm_name):
    config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=8 * 1024 * 1024, use_lazy=False, shm_name=shm_name
            )
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        l2_adapter_config=L2AdaptersConfig(
            [
                PluginL2AdapterConfig(
                    "lmcache.v1.platform.devices.rbln.rds_l2", "RdsL2Adapter"
                )
            ]
        ),
    )
    engine = MPCacheServerContext(config, chunk_size=16)
    module = EngineDrivenTransferModule(engine)
    lookup = LookupModule(engine)
    server = create_request_server(
        [module, lookup], MPServerConfig(host="127.0.0.1", port=port, transport="grpc")
    )
    try:
        server.start()
        pipe.send("ready")
        if pipe.recv() == "evict":
            sm = engine.storage_manager
            keys = engine.resolve_obj_keys(_key(), [0])[0]
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if any(size > 0 for size, _ in sm.get_l2_usages()):
                    if sm.delete_l1_keys(keys) == (1, 0):
                        break
                time.sleep(0.01)
            else:
                raise AssertionError("Object was not stored in RDS and evicted from L1")
            pipe.send("evicted")
            pipe.recv()
    finally:
        server.close()
        lookup.close()
        module.close()
        engine.close()
        pipe.close()


@pytest.mark.rbln
@pytest.mark.parametrize("use_shm", [False, True], ids=["inline", "shm"])
def test_rds_restores_after_l1_eviction(use_shm, unused_tcp_port):
    rds = pytest.importorskip("rebel.rds")
    if not rds.is_available() or not torch.rbln.is_available():
        pytest.skip("RDS and RBLN devices required")
    ctx = get_context("spawn")
    parent, child = ctx.Pipe()
    shm_name = f"rds_{uuid4().hex[:12]}" if use_shm else ""
    process = ctx.Process(target=_serve, args=(child, unused_tcp_port, shm_name))
    process.start()
    child.close()
    try:
        assert parent.poll(60) and parent.recv() == "ready"
        client = RequestClientFactory.create(f"grpc://127.0.0.1:{unused_tcp_port}")
        worker = EngineDrivenTransferContext(1, client)
        try:
            # Non-sector-sized state; other blocks must stay intact.
            expected = torch.zeros((4, 1, 96), dtype=torch.uint8)
            expected[1, 0] = torch.arange(96, dtype=torch.uint8)
            layer = torch.empty_like(expected, device="rbln:0")
            torch.rbln.bind_device_memory(layer)
            layer.copy_(expected)
            caches = {"state": layer}
            worker.register(
                caches,
                "rds-test",
                1,
                1,
                5.0,
                engine_group_infos=[EngineGroupInfo(0, (0,), tokens_per_block=16)],
                lmcache_chunk_tokens=16,
            )
            key = _key()
            assert worker.submit_store("rds", key, caches, [[1]], None, 1).result(
                timeout=10
            )
            parent.send("evict")
            assert parent.poll(30) and parent.recv() == "evicted"
            client.lookup(key, 1).result(timeout=10)
            assert client.wait_prefetch_status("rds", 5).result(timeout=10) == 16
            assert worker.submit_retrieve("rds", key, caches, [[2]], None, 1).result(
                timeout=10
            )
            expected[2] = expected[1]
            assert torch.equal(layer.cpu(), expected)
            client.end_session("rds").result(timeout=10)
            worker.unregister().result(timeout=10)
        finally:
            worker.close()
            client.close()
    finally:
        if process.is_alive():
            try:
                parent.send("stop")
            except BrokenPipeError:
                pass
        parent.close()
        process.join(20)
        if process.is_alive():
            process.terminate()
            process.join()
    assert process.exitcode == 0


@pytest.fixture
def cpu_rds(monkeypatch):
    from lmcache.v1.platform.devices.rbln import rds_l2

    import sys
    from types import ModuleType, SimpleNamespace
    from unittest.mock import Mock

    def restore(area, handle):
        area.copy_(handle.data)

    rds = SimpleNamespace(
        is_available=lambda: True,
        offload=lambda area: SimpleNamespace(data=area.clone(), close=Mock()),
        restore=restore,
    )
    rebel = ModuleType("rebel")
    rebel.rds = rds
    memory = ModuleType("torch_rbln.memory")
    memory.bind_device_memory = lambda area: None
    monkeypatch.setitem(sys.modules, "rebel", rebel)
    monkeypatch.setitem(sys.modules, "torch_rbln.memory", memory)
    monkeypatch.setattr(rds_l2, "_staging_device", lambda _: torch.device("cpu"))
    return rds


def _byte_buffer(data: bytes | bytearray) -> TensorMemoryObj:
    raw = torch.tensor(bytearray(data), dtype=torch.uint8)
    meta = MemoryObjMetadata(
        shape=raw.shape,
        dtype=raw.dtype,
        shapes=[raw.shape],
        dtypes=[raw.dtype],
        phy_size=raw.numel(),
        address=raw.data_ptr(),
        ref_count=1,
    )
    return TensorMemoryObj(raw, meta, parent_allocator=None)


def _wait(poll):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        result = poll()
        if result is not None:
            return result
        time.sleep(0.001)
    pytest.fail("No task completion")


@pytest.mark.parametrize(
    "hardware", [False, pytest.param(True, marks=pytest.mark.rbln)], ids=["cpu", "rbln"]
)
def test_rds_pinned_eviction_and_partial_batch(monkeypatch, request, hardware):
    """A pinned snapshot survives eviction and a failed sibling restore."""
    from lmcache.v1.common.api import MemoryLayoutDesc
    from lmcache.v1.distributed.api import ObjectKey
    from lmcache.v1.platform.devices.rbln import rds_l2

    if hardware:
        rds = pytest.importorskip("rebel.rds")
        if not rds.is_available() or not torch.rbln.is_available():
            pytest.skip("RDS and RBLN devices required")
        adapter = rds_l2.RdsL2Adapter({})
    else:
        rds = request.getfixturevalue("cpu_rds")
        adapter = rds_l2.RdsL2Adapter({})

    keys = [
        ObjectKey(
            chunk_hash=b"prefix", model_name="rds-test", kv_rank=0, object_group_id=i
        )
        for i in range(2)
    ]
    src = [_byte_buffer(bytearray([n]) * size) for n, size in ((9, 4097), (7, 31))]

    def bitmap(submit, poll):
        task = submit()
        return _wait(lambda: poll(task)).get_indices_list()

    try:
        store = adapter.submit_store_task(keys, src)
        assert (
            _wait(
                lambda: adapter.pop_completed_store_tasks().get(store)
            ).bytes_transferred()
            == 4128
        )
        assert adapter.get_usage().total_bytes_used == 3 * 4096
        # A serde caller may look up an object using its original layout.
        original = MemoryLayoutDesc([torch.Size([4096])], [torch.uint8])
        assert bitmap(
            lambda: adapter.submit_lookup_and_lock_task(
                keys, {0: original, 1: original}
            ),
            adapter.query_lookup_and_lock_result,
        ) == [0, 1]
        adapter.delete(keys)
        assert (
            bitmap(
                lambda: adapter.submit_lookup_and_lock_task(keys, {}),
                adapter.query_lookup_and_lock_result,
            )
            == []
        )

        dst = [_byte_buffer(bytearray(len(obj.byte_array))) for obj in src]
        restore = rds.restore

        def fail_large(area, handle):
            if area.numel() > 4096:
                raise OSError("injected read failure")
            restore(area, handle)

        with monkeypatch.context() as patch:
            patch.setattr(rds, "restore", fail_large)
            assert bitmap(
                lambda: adapter.submit_load_task(keys, dst), adapter.query_load_result
            ) == [1]
        assert dst[0].byte_array == bytearray(4097)
        wrong_dst = _byte_buffer(bytearray(4096))
        assert (
            bitmap(
                lambda: adapter.submit_load_task(keys[:1], [wrong_dst]),
                adapter.query_load_result,
            )
            == []
        )
        assert bitmap(
            lambda: adapter.submit_load_task(keys, dst), adapter.query_load_result
        ) == [0, 1]
        assert [bytes(obj.byte_array) for obj in dst] == [
            bytes(obj.byte_array) for obj in src
        ]
        adapter.submit_unlock(keys)
        assert (
            bitmap(
                lambda: adapter.submit_lookup_and_lock_task(keys, {}),
                adapter.query_lookup_and_lock_result,
            )
            == []
        )
        assert adapter.get_usage().total_bytes_used == 0
    finally:
        adapter.close()


@pytest.mark.parametrize(
    "case", ["size-change", "release-failure", "replacement-release-failure"]
)
def test_rds_replaces_unusable_entry(cpu_rds, monkeypatch, case):
    from unittest.mock import Mock

    from lmcache.v1.distributed.api import ObjectKey
    from lmcache.v1.platform.devices.rbln.rds_l2 import RdsL2Adapter

    adapter = RdsL2Adapter({})
    key = ObjectKey(chunk_hash=b"prefix", model_name="rds-test", kv_rank=0)
    offload = cpu_rds.offload
    release_error = case != "size-change"
    release = Mock(side_effect=OSError("release failed")) if release_error else Mock()

    def first_offload(area):
        handle = offload(area)
        handle.close = release
        return handle

    def store(data):
        obj = _byte_buffer(data)
        task = adapter.submit_store_task([key], [obj])
        return _wait(lambda: adapter.pop_completed_store_tasks().get(task))

    def lookup():
        task = adapter.submit_lookup_and_lock_task([key], {})
        return _wait(
            lambda: adapter.query_lookup_and_lock_result(task)
        ).get_indices_list()

    try:
        with monkeypatch.context() as patch:
            patch.setattr(cpu_rds, "offload", first_offload)
            assert store(b"a").is_successful()
        assert lookup() == [0]
        new_data = b"b" if case == "release-failure" else b"bc"
        if case == "release-failure":
            adapter.delete([key])
        else:
            assert not store(new_data).is_successful()
        release.assert_not_called()
        adapter.submit_unlock([key])
        if case == "replacement-release-failure":
            assert not store(new_data).is_successful()
        if release_error:
            assert lookup() == []
        replacement = store(new_data)
        assert replacement.is_successful()
        assert replacement.bytes_transferred() == len(new_data)
        assert lookup() == [0]
        dst = _byte_buffer(bytearray(len(new_data)))
        task = adapter.submit_load_task([key], [dst])
        assert _wait(lambda: adapter.query_load_result(task)).get_indices_list() == [0]
        assert dst.byte_array == new_data
        adapter.submit_unlock([key])
        capacity = 8192 if release_error else 4096
        assert adapter.get_usage().total_bytes_used == capacity
    finally:
        with (
            pytest.raises(RuntimeError, match="unreleased RDS")
            if release_error
            else nullcontext()
        ):
            adapter.close()
    release.assert_called_once()


def test_rds_close_reports_unreleased_handle_on_retry(cpu_rds):
    from unittest.mock import Mock

    from lmcache.v1.distributed.api import ObjectKey
    from lmcache.v1.platform.devices.rbln.rds_l2 import RdsL2Adapter

    adapter = RdsL2Adapter({})
    bad = cpu_rds.offload(torch.zeros(1))
    other = cpu_rds.offload(torch.zeros(1))
    bad.close.side_effect = OSError("partial release")
    cpu_rds.offload = Mock(side_effect=[bad, other])
    keys = [ObjectKey(bytes([i]), "release", 0) for i in range(2)]
    task = adapter.submit_store_task(keys, [_byte_buffer(b"x")] * 2)
    assert _wait(lambda: adapter.pop_completed_store_tasks().get(task)).is_successful()
    for _ in range(2):
        with pytest.raises(RuntimeError, match="unreleased RDS"):
            adapter.close()
    other.close.assert_called_once()
    bad.close.assert_called_once()
    assert adapter.get_usage().total_bytes_used == 4096


@pytest.mark.parametrize("used", [0, 125])
def test_rds_restores_serialized_payload_into_reserved_layout(cpu_rds, used):
    from lmcache.v1.distributed.api import ObjectKey
    from lmcache.v1.platform.devices.rbln.rds_l2 import RdsL2Adapter

    adapter = RdsL2Adapter({})
    key = ObjectKey(b"serialized", "variable-frame", 0)
    payload = bytes(range(used))
    src = _byte_buffer(payload + bytes(189 - used))
    src.set_used_size(used)
    try:
        task = adapter.submit_store_task([key], [src])
        result = _wait(lambda: adapter.pop_completed_store_tasks().get(task))
        assert result.is_successful() and result.bytes_transferred() == used
        task = adapter.submit_lookup_and_lock_task([key], {})
        assert _wait(
            lambda: adapter.query_lookup_and_lock_result(task)
        ).get_indices_list() == [0]
        dst = _byte_buffer(b"!" * 189)
        task = adapter.submit_load_task([key], [dst])
        assert _wait(lambda: adapter.query_load_result(task)).get_indices_list() == [0]
        assert dst.get_size() == used
        assert bytes(dst.byte_array) == payload
        assert dst.raw_data[used:].eq(ord("!")).all()
        task = adapter.submit_load_task([key], [dst])
        assert _wait(lambda: adapter.query_load_result(task)).get_indices_list() == [0]
        if used:
            dst.set_used_size(used - 1)
            task = adapter.submit_load_task([key], [dst])
            assert (
                _wait(lambda: adapter.query_load_result(task)).get_indices_list() == []
            )
        adapter.submit_unlock([key])
    finally:
        adapter.close()
