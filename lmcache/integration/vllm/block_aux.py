# SPDX-License-Identifier: Apache-2.0
"""Per-block auxiliary caches that move with an owner layer's blocks.

Some engines keep, beside a scheduled KV layer, a cache region that vLLM's
``KVCacheConfig`` does not describe: block ``b`` of the region belongs to block
``b`` of the owner layer's cache (the same block id space), so the region must
be stored and loaded with the owner group's blocks. The engine declares each
region with a :class:`BlockAuxSpec`; :func:`attach_block_aux_layers` adds the
regions to their owners' groups as extra layers before LMCache builds its
group infos.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Mapping
from dataclasses import fields, replace
from typing import TYPE_CHECKING, Any, Protocol

# Third Party
import torch

# First Party
from lmcache.integration.vllm.kv_cache_group_edits import (
    RegisteredKVCache,
    block_byte_rows,
)
from lmcache.integration.vllm.kv_cache_groups import (
    group_layer_specs,
    is_scratch_group,
)

if TYPE_CHECKING:
    # Third Party
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec


# MLA spec fields that describe the owner's physical page, with the values
# that describe a dense byte row instead. vLLM releases carry different
# subsets: ``storage_block_size`` before vllm-project/vllm#61452, the
# alignment and slot fields after it.
_MLA_PAGE_LAYOUT: dict[str, Any] = {
    "page_size_padded": None,
    "storage_block_size": None,
    "alignment": None,
    "state_content_bytes": None,
    "num_head_slots": None,
    "kv_head_major_slots": False,
}


def _is_mla_spec(spec: Any) -> bool:
    # By class name: vLLM's spec classes moved across releases.
    return any(cls.__name__ == "MLAAttentionSpec" for cls in type(spec).__mro__)


def _with_layers(group: Any, specs: dict[str, Any], extra: dict[str, Any]) -> Any:
    """Return ``group`` with the per-layer ``specs`` (its own plus ``extra``)."""
    if isinstance(getattr(group, "kv_cache_specs", None), dict):
        # vLLM with vllm-project/vllm#61452: layer_names derive from the specs.
        return replace(group, kv_cache_specs=specs)
    spec = group.kv_cache_spec
    if isinstance(getattr(spec, "kv_cache_specs", None), dict):
        spec = replace(spec, kv_cache_specs=specs)
    elif any(layer_spec != spec for layer_spec in extra.values()):
        # Third Party
        from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

        spec = UniformTypeKVCacheSpecs(block_size=spec.block_size, kv_cache_specs=specs)
    return replace(group, layer_names=list(specs), kv_cache_spec=spec)


def check_stage_holds_group_prefix(kv_cache_config: "KVCacheConfig") -> None:
    """Reject a pipeline stage whose groups would be misnumbered.

    LMCache numbers a stage's object groups by position and assumes each stage
    holds a prefix of the engine's groups. A stage that holds no layer of one
    group but holds a later, prefix-cached one would shift every later number
    against the other stages.

    Args:
        kv_cache_config: This stage's KV cache configuration.

    Raises:
        ValueError: If an empty group precedes a non-empty one, scratch groups
            aside.
    """
    missing = None
    for index, group in enumerate(kv_cache_config.kv_cache_groups):
        if is_scratch_group(group):
            # Never transferred, so an empty one shifts no object group.
            continue
        if not group.layer_names:
            if missing is None:
                missing = index
        elif missing is not None:
            raise ValueError(
                f"This pipeline stage holds no layer of KV cache group {missing} "
                f"but holds group {index}; LMCache would number this stage's "
                "object groups differently from the other stages"
            )


class BlockAuxSpec(Protocol):
    """An engine's declaration of one per-block auxiliary cache region.

    Attributes:
        owner: The layer whose blocks the region follows.
        block_shape: The shape of one block's region.
        dtype: The region's element type.
        prefix_cacheable: Whether a prefix hit needs the region's contents;
            regions that do not are left out of the transfer.
        verify_only: Whether only a spec-decode verify step reads the region;
            such regions are never transferred.
    """

    owner: str
    block_shape: tuple[int, ...]
    dtype: torch.dtype
    prefix_cacheable: bool
    verify_only: bool


def attach_block_aux_layers(
    kv_cache_config: "KVCacheConfig",
    kv_caches: Mapping[str, RegisteredKVCache],
    aux_specs: Mapping[str, BlockAuxSpec],
) -> tuple["KVCacheConfig", dict[str, RegisteredKVCache]]:
    """Add each transferred auxiliary region to its owner layer's group.

    Each region is registered as ``[#blocks, 1, nbytes]`` int8 (see
    :func:`block_byte_rows`) under the owner's spec. An MLA owner's spec is
    replaced by one that describes a byte row per logical block, since the
    region does not share the owner's attention state count or page size.
    Registered caches that belong to no group are dropped: the engine hands
    every cache over, including the regions it did not declare for transfer.

    Args:
        kv_cache_config: vLLM's KV cache configuration.
        kv_caches: The registered caches by layer name, already edited by
            :func:`apply_kv_cache_group_edits`.
        aux_specs: The regions to transfer, by layer name.

    Returns:
        The configuration with the regions in their owners' groups, and the
        caches of every grouped layer, in group order (see
        :func:`order_by_kv_cache_groups`).

    Raises:
        ValueError: If a region's owner is not a grouped layer, its cache is
            not one tensor matching its declared block shape and dtype, or the
            stage's groups would be misnumbered (see
            :func:`check_stage_holds_group_prefix`).
    """
    check_stage_holds_group_prefix(kv_cache_config)
    owners: dict[str, tuple[int, "KVCacheSpec"]] = {}
    for index, group in enumerate(kv_cache_config.kv_cache_groups):
        for name, spec in group_layer_specs(group).items():
            owners[name] = index, spec

    views = dict(kv_caches)
    additions: list[dict[str, "KVCacheSpec"]] = [
        {} for _ in kv_cache_config.kv_cache_groups
    ]
    for name, aux in aux_specs.items():
        if not aux.prefix_cacheable or aux.verify_only:
            continue
        if aux.owner not in owners:
            raise ValueError(f"{name}: unknown KV cache owner {aux.owner!r}")
        index, owner_spec = owners[aux.owner]
        cache = kv_caches[name]
        if not isinstance(cache, torch.Tensor):
            raise ValueError(f"{name}: expected one tensor, got {type(cache)}")
        view = block_byte_rows(cache, tuple(aux.block_shape), aux.dtype)
        if view is None:
            raise ValueError(
                f"{name}: expected dense blocks of {tuple(aux.block_shape)} "
                f"{aux.dtype}, got {tuple(cache.shape)} {cache.dtype}"
            )
        views[name] = view
        if _is_mla_spec(owner_spec):
            # One byte row per logical block, independent of the owner's
            # attention state count or physical page layout.
            layout = {f.name for f in fields(owner_spec)} & _MLA_PAGE_LAYOUT.keys()
            owner_spec = replace(
                owner_spec,
                tokens_per_state=owner_spec.block_size,
                head_size=view.shape[-1],
                dtype=view.dtype,
                **{name: _MLA_PAGE_LAYOUT[name] for name in layout},
            )
        additions[index][name] = owner_spec

    groups = [
        _with_layers(group, {**group_layer_specs(group), **extra}, extra)
        if extra
        else group
        for group, extra in zip(kv_cache_config.kv_cache_groups, additions, strict=True)
    ]

    config = replace(kv_cache_config, kv_cache_groups=groups)
    grouped = {name for group in groups for name in group.layer_names}
    return config, order_by_kv_cache_groups(
        config, {name: views[name] for name in views if name in grouped}
    )


def order_by_kv_cache_groups(
    kv_cache_config: "KVCacheConfig | None",
    kv_caches: Mapping[str, RegisteredKVCache],
) -> dict[str, RegisteredKVCache]:
    """Order the registered caches by vLLM's KV cache groups.

    :func:`create_engine_group_infos_from_vllm` numbers LMCache's object
    groups by the first registered cache of each group, so an engine that
    registers its caches in another order (layer index, with auxiliary
    regions beside their owners) would number them differently from the
    configuration. Caches that belong to no group keep their order after the
    grouped ones. Only registrations with auxiliary regions are reordered:
    reordering others would renumber object groups already stored under the
    engine's own registration order.

    Args:
        kv_cache_config: vLLM's KV cache configuration, or ``None``.
        kv_caches: The registered caches by layer name.

    Returns:
        A new ``dict`` with the same entries, grouped layers first in group
        and ``layer_names`` order.
    """
    if kv_cache_config is None:
        return dict(kv_caches)
    ordered = {
        name: kv_caches[name]
        for group in kv_cache_config.kv_cache_groups
        for name in group.layer_names
        if name in kv_caches
    }
    ordered.update(
        (name, cache) for name, cache in kv_caches.items() if name not in ordered
    )
    return ordered
