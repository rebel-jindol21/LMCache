# SPDX-License-Identifier: Apache-2.0
"""Engine-driven MP L2 plugin backed by Rebellions Direct Storage."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import count
from typing import TYPE_CHECKING, Any, TypeVar
import threading

# Third Party
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.internal_api import L2StoreResult
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.platform import create_event_notifier

if TYPE_CHECKING:
    from rebel.rds import OffloadHandle

    from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
    from lmcache.v1.distributed.internal_api import L1MemoryDesc
    from lmcache.v1.memory_management import MemoryObj
    from lmcache.v1.platform.event_notifier import EventNotifier

logger = init_logger(__name__)
_Result = TypeVar("_Result")


def _staging_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type != "rbln":
        raise ValueError("RDS staging requires an RBLN device")
    return device


@dataclass
class _Entry:
    handle: OffloadHandle
    payload_size: int
    # A serialized object's declared layout can include unused buffer space.
    layout_size: int
    readers: int = 0
    pending_delete: bool = False


class RdsL2Adapter(L2AdapterInterface):
    """Serialize RDS operations on a private worker and reuse one staging area.

    Lookup and eviction wait behind I/O to preserve snapshot ordering.
    A zero max_capacity_bytes disables LMCache capacity-based eviction.
    """

    def __init__(
        self, config: dict[str, Any], l1_memory_desc: L1MemoryDesc | None = None
    ) -> None:
        from rebel import rds
        from torch_rbln.memory import bind_device_memory

        super().__init__(max_capacity_bytes=int(config.get("max_capacity_bytes", 0)))
        self._device = _staging_device(config.get("device", "rbln:0"))
        if not rds.is_available():
            raise RuntimeError("No RDS storage device is available")
        self._rds = rds
        self._bind = bind_device_memory
        self._staging: torch.Tensor | None = None
        self._entries: dict[ObjectKey, _Entry] = {}
        self._failed_releases: list[OffloadHandle] = []
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rds-l2")
        self._ids = count()
        self._lock = threading.Lock()
        self._stores: dict[int, Future[L2StoreResult]] = {}
        self._lookups: dict[int, Future[Bitmap]] = {}
        self._loads: dict[int, Future[Bitmap]] = {}
        self._store_event = create_event_notifier()
        self._lookup_event = create_event_notifier()
        self._load_event = create_event_notifier()

    @staticmethod
    def _transfer_size(size: int) -> int:
        # Even an empty serialized frame owns one addressable RDS sector.
        return max(1, (size + 4095) // 4096) * 4096

    def _area(self, size: int) -> torch.Tensor:
        aligned = self._transfer_size(size)
        if self._staging is None or self._staging.numel() != aligned:
            area = torch.empty(aligned, dtype=torch.uint8, device=self._device)
            self._bind(area)
            self._staging = area
        return self._staging

    def _submit(
        self,
        operation: Callable[[], _Result],
        results: dict[int, Future[_Result]],
        event: EventNotifier,
    ) -> int:
        with self._lock:
            task = next(self._ids)
            future = self._executor.submit(operation)
            results[task] = future
            future.add_done_callback(lambda _: event.notify())
        return task

    def get_store_event_fd(self) -> int:
        return self._store_event.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        return self._lookup_event.fileno()

    def get_load_event_fd(self) -> int:
        return self._load_event.fileno()

    def submit_store_task(self, keys: list[ObjectKey], objects: list[MemoryObj]) -> int:
        if len(keys) != len(objects):
            raise ValueError("Expected one source buffer per key")

        def store() -> L2StoreResult:
            success = True
            written = 0
            for key, obj in zip(keys, objects, strict=True):
                try:
                    data = memoryview(obj.byte_array).cast("B")
                    size = len(data)
                    layout_size = obj.metadata.get_size()
                    if not layout_size or size > layout_size:
                        raise ValueError(
                            f"Invalid RDS payload of {size} bytes for a "
                            f"{layout_size}-byte layout"
                        )
                    entry = self._entries.get(key)
                    if entry is not None:
                        if (
                            entry.payload_size == size
                            and entry.layout_size == layout_size
                        ):
                            entry.pending_delete = False
                            continue
                        if entry.readers:
                            logger.warning(
                                "Cannot replace RDS entry %s while it has readers",
                                key,
                            )
                            success = False
                            continue
                        if not self._remove(key, entry):
                            success = False
                            continue
                    area = self._area(size)
                    if size:
                        area[:size].copy_(torch.frombuffer(data, dtype=torch.uint8))
                    if size < area.numel():
                        area[size:].copy_(
                            torch.zeros(area.numel() - size, dtype=torch.uint8)
                        )
                    handle = self._rds.offload(area)
                    self._entries[key] = _Entry(handle, size, layout_size)
                    written += size
                    self._notify_keys_stored([key], [area.numel()])
                except Exception:
                    logger.exception("RDS store failed for %s", key)
                    success = False
            return L2StoreResult(success, written)

        return self._submit(store, self._stores, self._store_event)

    def pop_completed_store_tasks(self) -> dict[int, L2StoreResult]:
        with self._lock:
            done = [i for i, future in self._stores.items() if future.done()]
            return {i: self._stores.pop(i).result() for i in done}

    def submit_lookup_and_lock_task(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> int:
        # The lookup layout describes the original object. A serde wrapper
        # may actually store a differently sized buffer under this key.
        def lookup() -> Bitmap:
            found = Bitmap(len(keys))
            for idx, key in enumerate(keys):
                entry = self._entries.get(key)
                if entry is not None and not entry.pending_delete:
                    entry.readers += 1
                    found.set(idx)
            return found

        return self._submit(lookup, self._lookups, self._lookup_event)

    def _poll(self, tasks: dict[int, Future[Bitmap]], task_id: int) -> Bitmap | None:
        with self._lock:
            future = tasks.get(task_id)
            if future is None or not future.done():
                return None
            return tasks.pop(task_id).result()

    def query_lookup_and_lock_result(self, task_id: int) -> Bitmap | None:
        return self._poll(self._lookups, task_id)

    def submit_load_task(self, keys: list[ObjectKey], objects: list[MemoryObj]) -> int:
        if len(keys) != len(objects):
            raise ValueError("Expected one destination buffer per key")

        def load() -> Bitmap:
            found = Bitmap(len(keys))
            first_mismatch = None
            mismatches = 0
            for idx, (key, obj) in enumerate(zip(keys, objects, strict=True)):
                entry = self._entries.get(key)
                if entry is None or not entry.readers:
                    continue
                try:
                    dst = memoryview(obj.byte_array).cast("B")
                    requested = obj.metadata.get_size()
                    size = entry.payload_size
                    if requested != entry.layout_size or len(dst) < size:
                        mismatches += 1
                        if first_mismatch is None:
                            first_mismatch = (
                                key,
                                entry.layout_size,
                                requested,
                                size,
                                len(dst),
                            )
                        continue
                    area = self._area(size)
                    self._rds.restore(area, entry.handle)
                    if size:
                        torch.frombuffer(dst, dtype=torch.uint8, count=size).copy_(
                            area[:size]
                        )
                    if size < len(dst):
                        obj.set_used_size(size)
                    found.set(idx)
                except Exception:
                    logger.exception("RDS load failed for %s", key)
            loaded = [keys[i] for i in found.get_indices_list()]
            if loaded:
                self._notify_keys_accessed(loaded)
            if first_mismatch is not None:
                self._log_size_mismatches(mismatches, *first_mismatch)
            return found

        return self._submit(load, self._loads, self._load_event)

    def query_load_result(self, task_id: int) -> Bitmap | None:
        return self._poll(self._loads, task_id)

    @staticmethod
    def _log_size_mismatches(
        count: int,
        key: ObjectKey,
        stored: int,
        requested: int,
        payload: int,
        available: int,
    ) -> None:
        logger.warning(
            "RDS skipped %d entries with incompatible sizes; first key %s "
            "has a %d-byte layout, requested %d bytes (payload %d, available %d)",
            count,
            key,
            stored,
            requested,
            payload,
            available,
        )

    def _remove(self, key: ObjectKey, entry: _Entry) -> bool:
        del self._entries[key]
        try:
            entry.handle.close()
        except Exception:
            # A partial release invalidates the snapshot. Keep its capacity
            # charged while the SDK cannot confirm which chunks were freed.
            self._failed_releases.append(entry.handle)
            logger.exception("Failed to release RDS handle for %s", key)
            self._notify_keys_deleted([key], [0])
            return False
        self._notify_keys_deleted([key], [self._transfer_size(entry.payload_size)])
        return True

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        def unlock() -> None:
            for key in keys:
                entry = self._entries.get(key)
                if entry is not None and entry.readers:
                    entry.readers -= 1
                    if entry.pending_delete and not entry.readers:
                        self._remove(key, entry)

        self._executor.submit(unlock)

    def delete(self, keys: list[ObjectKey]) -> None:
        def discard() -> None:
            for key in keys:
                entry = self._entries.get(key)
                if entry is None:
                    continue
                entry.pending_delete = True
                if not entry.readers:
                    self._remove(key, entry)

        self._executor.submit(discard)

    def get_memory_tags(self) -> MemoryTags:
        return MemoryTags(MemorySegment.STORAGE, MemoryResidency.LOCAL)

    def close(self) -> None:
        """Drain I/O and report handles the SDK could not safely release."""
        self._executor.shutdown(wait=True)
        for key, entry in list(self._entries.items()):
            self._remove(key, entry)
        self._staging = None
        for event in (self._store_event, self._lookup_event, self._load_event):
            event.close()
        if self._failed_releases:
            # OffloadHandle.close() can free some chunks before it raises.
            # The SDK does not identify which remain safe to free on retry.
            raise RuntimeError(
                f"{len(self._failed_releases)} unreleased RDS handle(s) after close"
            )
