# SPDX-License-Identifier: Apache-2.0
"""Registration of per-block auxiliary caches through LMCacheMPConnector."""

# Standard
from dataclasses import dataclass
from unittest.mock import Mock

# Third Party
import pytest
import torch

pytest.importorskip("vllm")
# Third Party
from vllm.v1.kv_cache_interface import (  # noqa: E402
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    MLAAttentionSpec,
)

# First Party
from lmcache.integration.vllm import (  # noqa: E402
    lmcache_mp_connector as connector_module,
)
from lmcache.integration.vllm.block_aux import attach_block_aux_layers  # noqa: E402
from lmcache.integration.vllm.vllm_multi_process_adapter import (  # noqa: E402
    LMCacheMPWorkerAdapter,
)

STATE = MambaSpec(
    block_size=16,
    shapes=((2, 4),),
    dtypes=(torch.float32,),
    mamba_cache_mode="align",
)


@dataclass(frozen=True)
class ScratchSpec(MambaSpec):
    """A state vLLM never prefix-caches, so LMCache never transfers its group."""

    @property
    def prefix_cacheable(self) -> bool:
        return False


SCRATCH = ScratchSpec(**{k: getattr(STATE, k) for k in STATE.__dataclass_fields__})


@dataclass(frozen=True)
class AuxSpec:
    owner: str
    block_shape: tuple[int, ...]
    dtype: torch.dtype
    prefix_cacheable: bool = True
    verify_only: bool = False


def _connector(config, monkeypatch, defer=False):
    """A connector whose LMCache adapter records instead of sending.

    ``defer`` stands for a vLLM with the ``on_kv_cache_ready`` hook.
    """
    connector = object.__new__(connector_module.LMCacheMPConnector)
    connector._defer_kv_registration = defer
    connector._pending_kv_caches = None
    connector._kv_cache_ready = False
    connector._kv_cache_config = config
    connector._vllm_config = None
    connector._save_unfull_chunk = False
    connector._dcp_size = connector._kv_tp_size = 1
    connector.dispatcher = None
    adapter = object.__new__(LMCacheMPWorkerAdapter)
    adapter.lmcache_tokens_per_chunk = 16
    adapter._send_register_kv_caches_request = Mock()
    adapter.start_heartbeat = Mock()
    connector.worker_adapter = adapter
    monkeypatch.setattr(
        connector_module, "vllm_layout_hints", lambda _: {"kv_layout": "HND"}
    )
    return connector, adapter


@pytest.mark.parametrize("attention_owner", [False, True], ids=["recurrent", "mla"])
def test_block_aux_registration_preserves_owner_and_storage(
    attention_owner, monkeypatch
):
    other = (
        MLAAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float32
        )
        if attention_owner
        else STATE
    )
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["a"], STATE),
            KVCacheGroupSpec(["b"], other),
        ],
    )
    connector, adapter = _connector(config, monkeypatch)
    states = torch.zeros((3, 2, 4), dtype=torch.float32)
    backing = torch.zeros((3, 12), dtype=torch.int16)
    caches = {
        "b": torch.zeros(3, 16, 8) if attention_owner else states.clone(),
        "a": states,
        "aux": backing[:, :7].unsqueeze(-1),
        "scratch": states,
        "verify": states,
    }
    connector.register_block_aux_kv_caches(
        {
            "aux": AuxSpec("b", (7,), torch.int16),
            "scratch": AuxSpec("a", (2, 4), torch.float32, prefix_cacheable=False),
        }
    )

    # A second registration (a resize) starts again from vLLM's groups.
    previous = torch.zeros_like(backing)
    connector.register_kv_caches({**caches, "aux": previous[:, :7].unsqueeze(-1)})
    adapter._send_register_kv_caches_request.reset_mock()
    connector.register_kv_caches(caches)

    views = adapter.kv_caches
    infos = adapter.engine_group_infos
    assert list(views) == ["a", "b", "aux"]
    adapter._send_register_kv_caches_request.assert_called_once_with(views)
    assert config.kv_cache_groups[1].layer_names == ["b"]
    assert [(i.engine_group_id, list(i.layer_indices)) for i in infos] == [
        (0, [0]),
        (1, [1]),
        (1, [2]),
    ]
    assert infos[-1].recurrent_state == (not attention_owner)
    assert infos[-1].tokens_per_block == 16
    # The recurrent state is one byte row per block over the same storage.
    assert views["a"].shape == (3, 1, 32) and views["a"].dtype == torch.int8
    views["a"][2].fill_(1)
    assert states[2].count_nonzero() == 8
    views["aux"][1].fill_(-1)
    assert backing[1].tolist() == [-1] * 7 + [0] * 5
    assert backing[0].count_nonzero() == backing[2].count_nonzero() == 0
    assert previous.count_nonzero() == 0


@pytest.mark.parametrize("owners", [("a", "b"), ("b", "a")], ids=["a-first", "b-first"])
def test_aux_tensors_stay_with_their_engine_group(owners, monkeypatch):
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec([name], STATE) for name in ("a", "b")],
    )
    connector, adapter = _connector(config, monkeypatch)
    caches = {name: torch.zeros(3, 7) for name in ("extra_b", "extra_a")}
    caches.update({name: torch.zeros(3, 2, 4) for name in ("b", "a")})
    connector.register_block_aux_kv_caches(
        {f"extra_{name}": AuxSpec(name, (7,), torch.float32) for name in owners}
    )

    connector.register_kv_caches(caches)

    names = list(adapter.kv_caches)
    assert [
        (info.engine_group_id, [names[i] for i in info.layer_indices])
        for info in adapter.engine_group_infos
    ] == [(0, ["a"]), (0, ["extra_a"]), (1, ["b"]), (1, ["extra_b"])]


def test_registration_without_aux_keeps_the_engine_order(monkeypatch):
    # Reordering would renumber object groups already stored under this order.
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec([name], STATE) for name in ("a", "b")],
    )
    connector, adapter = _connector(config, monkeypatch)

    connector.register_kv_caches({name: torch.zeros(3, 2, 4) for name in ("b", "a")})

    assert list(adapter.kv_caches) == ["b", "a"]


@pytest.mark.parametrize(
    ("stage_groups", "registers"),
    [
        ([(["a"], STATE), ([], STATE), (["c"], STATE)], False),
        ([(["a"], STATE), (["b"], STATE), ([], STATE)], True),
        ([([], SCRATCH), (["b"], STATE)], True),
    ],
    ids=["missing-middle-group", "missing-trailing-group", "missing-scratch-group"],
)
def test_a_stage_with_aux_registers_only_a_prefix_of_engine_groups(
    stage_groups, registers, monkeypatch
):
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(names, spec) for names, spec in stage_groups],
    )
    connector, adapter = _connector(config, monkeypatch)
    caches = {name: torch.zeros(3, 2, 4) for names, _ in stage_groups for name in names}
    connector.register_block_aux_kv_caches({})

    if registers:
        connector.register_kv_caches(caches)
        adapter._send_register_kv_caches_request.assert_called_once()
    else:
        with pytest.raises(ValueError, match="holds no layer of KV cache group 1"):
            connector.register_kv_caches(caches)
        adapter._send_register_kv_caches_request.assert_not_called()


@dataclass(frozen=True)
class SpecsGroup:
    """A KV cache group as vLLM builds it after vllm-project/vllm#61452."""

    kv_cache_specs: dict
    manager_config: object = "full-attention"
    prefix_cacheable: bool = True

    @property
    def layer_names(self) -> list[str]:
        return list(self.kv_cache_specs)


@dataclass(frozen=True)
class MLAAttentionSpec61452:
    """The MLA spec fields that describe a page after vllm-project/vllm#61452."""

    block_size: int
    num_kv_heads: int
    head_size: int
    dtype: torch.dtype
    tokens_per_state: int = 1
    page_size_padded: int | None = None
    alignment: int | None = None
    state_content_bytes: int | None = None
    num_head_slots: int | None = None
    kv_head_major_slots: bool = False


MLAAttentionSpec61452.__name__ = "MLAAttentionSpec"


def test_aux_on_an_mla_owner_with_the_specs_of_a_later_vllm():
    # Every page layout field away from its default, so none can leak into
    # the aux byte row.
    owner = MLAAttentionSpec61452(
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
        page_size_padded=1024,
        alignment=64,
        state_content_bytes=512,
        num_head_slots=2,
        kv_head_major_slots=True,
    )
    config = KVCacheConfig(
        num_blocks=3, kv_cache_tensors=[], kv_cache_groups=[SpecsGroup({"b": owner})]
    )

    config, views = attach_block_aux_layers(
        config,
        {"b": torch.zeros(3, 16, 8), "aux": torch.zeros(3, 7, dtype=torch.int16)},
        {"aux": AuxSpec("b", (7,), torch.int16)},
    )

    (group,) = config.kv_cache_groups
    assert list(views) == group.layer_names == ["b", "aux"]
    assert group.kv_cache_specs["b"] is owner
    assert group.kv_cache_specs["aux"] == MLAAttentionSpec61452(
        block_size=16,
        num_kv_heads=1,
        head_size=14,
        dtype=torch.int8,
        tokens_per_state=16,
    )


def test_deferred_registration_attaches_aux_at_readiness(monkeypatch):
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["a"], STATE)],
    )
    connector, adapter = _connector(config, monkeypatch, defer=True)
    connector.register_block_aux_kv_caches({"aux": AuxSpec("a", (7,), torch.float32)})
    connector.register_kv_caches(
        {"a": torch.zeros(3, 2, 4), "aux": torch.zeros(3, 7), "verify": torch.zeros(3)}
    )
    adapter._send_register_kv_caches_request.assert_not_called()

    connector.on_kv_cache_ready()

    assert list(adapter.kv_caches) == ["a", "aux"]
    assert [list(i.layer_indices) for i in adapter.engine_group_infos] == [[0], [1]]
    adapter.start_heartbeat.assert_called_once()
