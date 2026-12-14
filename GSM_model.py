"""Standalone GSM U with mHC, Kimi K3.1 Stable LatentMoE and native Engram.

GSM uses grouped Encoder archives and one shared Decoder window, without
the latent refinement stage.

Model entry points
    GSMConfig describes the architecture independently of the training recipe.
    GroupedGSM.forward consumes packed token IDs or precomputed embeddings.
    Use unshifted labels with -100 for unsupervised tokens. The model shifts
    labels once and normalizes CE by supervised tokens and KL by valid inputs.
    optimizer_groups exposes the Engram table LR multiplier. The optimizer
    and its schedule are supplied by the caller.

MoE training
    Configure n_routed_experts and n_activated_experts to enable Stable
    LatentMoE. ffn_dim is the width of one expert (None uses the K3.1 ratio).
    Call begin_moe_step() before the accumulation loop and finish_moe_step()
    after backward and optimizer.step(). Only the next step uses the pooled
    quantile bias. Inference uses the stored bias and needs no statistics.
    Move the model with to(device=...). GSMConfig.dtype controls the expert
    dtype, while the router and its persistent QB bias use FP32.

Attention and state
    Each Encoder layer has raw window KV. The configured Encoder owners
    complete compressed KV groups and select one TopK per query, shared by
    their consumers. One projection of the folded Encoder output supplies
    the window KV for every Decoder layer. Each layer computes its own Q,
    attention, grouped O, mHC and FFN. Rotary-Free Value reads the
    unrotated Key prefix in PV.
    Cache storage retains full Key width. The incremental entry points are
    in gsm_engram_inference.py.

Indexer supervision
    Default pretraining uses one pass with indexer_feedback=False, including QA.
    The separate from-scratch FD ablation enables feedback from the first
    update on valid adjacent tokens within each document, using shared
    Decoder KV within each pass. It does not load pretrained weights.
    For mid-training enable indexer_feedback, load_pretrained_for_feedback
    and build the optimizer over the whole model. The default FD source is
    token t-1's folded input to the last Decoder block's attention RMSNorm.
    The guide stops there at any depth. By default the guide pass retains
    its gradient graph and uses a separate, non-affine RMSNorm for feedback.
    Only the prediction pass projects to the vocabulary and trains with CE.

    Each Encoder Indexer owner adds an independent zero-up projection of
    the shared normalized guide to its query before RoPE. Only the Indexer
    KL trains these projections. Its teacher and the ordinary Indexer inputs
    are detached, but the guide is differentiable. The owner supplies the
    teacher unless indexer_group_supervision averages KL over its group.

The model implements algorithmic optimizations with PyTorch fallbacks.
Kernel replacement points are annotated in place. NumPy reproduces Engram
hash seeds and the fast tokenizer is needed only to build a token map.
"""

from contextlib import nullcontext
from dataclasses import dataclass, field
from hashlib import sha256
from math import ceil, floor, isfinite, isqrt, log, pi
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class GSMConfig:
    """Sizes, owner schedules and supervision settings for one model.

    Layer IDs are zero-based across Encoder and Decoder. RoPE widths count
    real channels, with two channels per retained rotation pair.
    """

    vocab_size: int
    dim: int
    encoder_layers: int
    decoder_layers: int
    encoder_kv_layers: tuple[int, ...]
    ffn_dim: int | None
    n_heads: int
    head_dim: int
    rope_head_dim: int
    q_lora_rank: int
    o_groups: int
    o_lora_rank: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    window_size: int
    max_seq_len: int
    engram_layers: tuple[int, ...]
    decoder_window_size: int | None = None
    compress_ratio: int = 2
    rope_theta: float = 10_000.0
    compress_rope_theta: float = 160_000.0
    original_seq_len: int = 0
    rope_factor: float = 1.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    norm_eps: float = 1e-20
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    swiglu_limit: float = 10.0
    engram_bucket_start: int | None = None
    engram_head_dim: int | None = None
    engram_pad_id: int | None = None
    engram_max_ngram_size: int = 4
    engram_n_heads: int = 8
    engram_num_embeddings: tuple[int, ...] | None = None
    engram_compressed_vocab_size: int | None = None
    engram_lr_multiplier: float = 4.0
    indexer_feedback: bool = False
    indexer_feedback_rank: int | None = None
    indexer_feedback_backprop: bool = True
    indexer_loss_weight: float = 1.0
    init_std: float = 0.02
    hc_scale_init: float = 0.01
    dtype: str = "bf16"
    seed: int = 42
    query_tile: int = 64
    index_key_tile: int = 1024
    ce_chunk_size: int = 1024
    checkpoint_layers: tuple[int, ...] = ()
    replay_index_selection: bool = True
    indexer_group_supervision: bool = False
    main_rope_dim: int | None = None
    n_routed_experts: int = 0
    n_activated_experts: int = 0
    n_shared_experts: int = 1
    moe_latent_dim: int | None = None
    moe_rms_eps: float = 1e-5
    moe_qb_bins: int = 1000
    # The 28FD experiment used the final block's pre-attention input.
    # Its position follows decoder depth. Explicit last_block_output gives LastFD.
    indexer_feedback_source: str = "last_block_input"

    @classmethod
    def from_dict(cls, values):
        """Load GSM settings, accepting the equivalent DSv4.1-Flash Engram names."""
        options = dict(values)
        for removed in ("indexer_lm_feedback", "indexer_lm_keep_kl"):
            if options.pop(removed, False) is not False:
                raise ValueError(f"{removed} is unsupported in this standalone model")
        options.pop("reuse_indexer_logz", None)
        if options.get("n_routed_experts", 0):
            options.setdefault("ffn_dim", None)
        for official, local in (("engram_layer_ids", "engram_layers"),
                                ("engram_vocab_size", "engram_bucket_start"),
                                ("engram_pad_token_id", "engram_pad_id")):
            if official in options:
                value = options.pop(official)
                if local == "engram_layers":
                    value = tuple(value)
                    if local in options:
                        options[local] = tuple(options[local])
                if local in options and options[local] != value:
                    raise ValueError(f"Conflicting Engram fields {official} and {local}")
                options[local] = value
        return cls(**options)

    def __post_init__(self):
        for name in ("encoder_kv_layers", "engram_layers", "checkpoint_layers"):
            values = tuple(getattr(self, name))
            if any(type(i) is not int or i < 0 for i in values) or values != tuple(sorted(set(values))):
                raise ValueError(f"{name} must contain sorted, unique, zero-based layer IDs")
            object.__setattr__(self, name, values)
        if self.indexer_feedback_rank is None:
            object.__setattr__(self, "indexer_feedback_rank", self.q_lora_rank)
        if self.main_rope_dim is None:
            object.__setattr__(self, "main_rope_dim", self.rope_head_dim)
        for name in ("indexer_feedback", "indexer_feedback_backprop", "indexer_group_supervision"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if self.indexer_feedback_source not in ("last_block_input", "last_block_output"):
            raise ValueError("indexer_feedback_source must be last_block_input or last_block_output")
        if type(self.n_routed_experts) is not int or type(self.n_activated_experts) is not int:
            raise ValueError("Expert counts must be integers")
        if self.n_routed_experts:
            if not 0 < self.n_activated_experts < self.n_routed_experts:
                raise ValueError("Stable LatentMoE needs at least one selected and one unselected expert")
            if self.moe_latent_dim is None:
                object.__setattr__(self, "moe_latent_dim", self.dim // 2)
            if self.ffn_dim is None:
                object.__setattr__(self, "ffn_dim", round(self.dim * 3 / 7))
            if (type(self.moe_latent_dim) is not int or not 0 < self.moe_latent_dim < self.dim
                    or type(self.n_shared_experts) is not int or self.n_shared_experts < 1
                    or type(self.moe_qb_bins) is not int or self.moe_qb_bins < 2
                    or not isfinite(self.moe_rms_eps) or self.moe_rms_eps <= 0):
                raise ValueError("Invalid LatentMoE width, shared expert count or Quantile Balancing settings")
        elif self.n_activated_experts or self.moe_latent_dim is not None:
            raise ValueError("Configure routed experts before enabling LatentMoE routing")
        positive = (
            self.vocab_size, self.dim, self.encoder_layers, self.decoder_layers,
            self.ffn_dim, self.n_heads, self.head_dim,
            self.rope_head_dim, self.q_lora_rank, self.o_groups, self.o_lora_rank,
            self.index_n_heads, self.index_head_dim, self.index_topk,
            self.window_size, self.max_seq_len, self.hc_mult, self.hc_sinkhorn_iters,
            self.indexer_feedback_rank, self.query_tile,
            self.index_key_tile, self.ce_chunk_size,
        )
        scalars = (self.norm_eps, self.hc_eps, self.swiglu_limit, self.rope_theta,
                   self.compress_rope_theta, self.init_std, self.engram_lr_multiplier)
        if any(type(n) is not int or n < 1 for n in positive) or any(not isfinite(x) or x <= 0 for x in scalars):
            raise ValueError("Model sizes, tiles, epsilons and SwiGLU limit must be positive")
        if self.decoder_window_size is not None and (type(self.decoder_window_size) is not int or self.decoder_window_size < 1):
            raise ValueError("decoder_window_size must be a positive integer")
        if self.n_heads % self.o_groups:
            raise ValueError("Output heads must form complete groups")
        if type(self.compress_ratio) is not int or self.compress_ratio < 2:
            raise ValueError("compress_ratio must be an integer of at least two")
        if self.rope_head_dim % 2 or self.rope_head_dim > self.index_head_dim:
            raise ValueError("Use an even RoPE suffix that fits the Indexer")
        if (type(self.main_rope_dim) is not int or self.main_rope_dim % 2
                or not 0 < self.main_rope_dim <= self.rope_head_dim or self.main_rope_dim >= self.head_dim):
            raise ValueError("Main RoPE requires an even suffix and a nonempty Rotary-Free Value prefix")
        if type(self.original_seq_len) is not int or self.original_seq_len < 0:
            raise ValueError("original_seq_len must be a nonnegative integer")
        if not isfinite(self.rope_factor) or self.rope_factor < 1 or (self.rope_factor != 1 and (
            not self.original_seq_len or self.compress_rope_theta <= 1
            or not isfinite(self.beta_fast) or not isfinite(self.beta_slow) or not self.beta_fast > self.beta_slow > 0
        )):
            raise ValueError("Scaled RoPE needs a positive original context and valid YaRN settings")
        if any(i >= self.encoder_layers for i in self.encoder_kv_layers):
            raise ValueError("Compressed banks belong to Encoder layers")
        if any(i >= self.total_layers for i in self.engram_layers):
            raise ValueError("Engram layer is outside the backbone")
        if self.checkpoint_layers and self.checkpoint_layers[-1] >= self.total_layers:
            raise ValueError("Activation checkpoint layer is outside the backbone")
        if self.engram_layers and (type(self.engram_bucket_start) is not int or self.engram_bucket_start < 2
                or type(self.engram_head_dim) is not int or self.engram_head_dim < 1
                or type(self.engram_pad_id) is not int or not 0 <= self.engram_pad_id < self.vocab_size
                or type(self.engram_n_heads) is not int or self.engram_n_heads < 1
                or type(self.engram_max_ngram_size) is not int or self.engram_max_ngram_size < 2):
            raise ValueError("Configure Engram's bucket start, hash heads, head width, pad ID and maximum n-gram size")
        if self.engram_num_embeddings is not None:
            rows = tuple(self.engram_num_embeddings)
            if len(rows) != len(self.engram_layers) or any(type(n) is not int or n < 1 for n in rows):
                raise ValueError("Specify one positive unpadded Engram table size per insertion layer")
            object.__setattr__(self, "engram_num_embeddings", rows)
        size = self.engram_compressed_vocab_size
        if self.engram_layers and size is not None and (type(size) is not int or not 1 <= size <= self.vocab_size):
            raise ValueError("Invalid expected size of the compressed Engram vocabulary")
        if not isfinite(self.hc_scale_init) or not isfinite(self.indexer_loss_weight) or self.indexer_loss_weight < 0:
            raise ValueError("mHC scale must be finite and Indexer loss weight finite and nonnegative")
        if self.dtype not in ("bf16", "fp32"):
            raise ValueError("dtype must be 'bf16' or 'fp32'")

    @property
    def total_layers(self):
        return self.encoder_layers + self.decoder_layers

    @property
    def value_head_dim(self):
        return self.head_dim - self.main_rope_dim

    @property
    def memory_window(self):
        return self.window_size + self.index_topk if self.decoder_window_size is None else self.decoder_window_size

    @property
    def storage_dtype(self):
        return torch.bfloat16 if self.dtype == "bf16" else torch.float32


@dataclass(frozen=True)
class _Positions:
    source: Tensor
    rope: Tensor
    document: Tensor
    valid: Tensor


@dataclass(frozen=True)
class _FeedbackRows:
    rows: Tensor
    hidden: Tensor


@dataclass(frozen=True)
class _Bank:
    value: Tensor  # Full shared Key. PV reads only its unrotated prefix.
    source: Tensor
    complete: Tensor
    document: Tensor
    valid: Tensor
    index_key: Tensor | None = None

    def fields(self):
        return self.value, self.source, self.complete, self.document, self.valid, self.index_key


class _CacheBank:
    """A mirrored raw-window ring or an amortized-growth completed archive.

    Mirroring gives one ordered view after wraparound. The archive grows in
    chunks and is shared by all queries that read the same Encoder owner.
    """

    def __init__(self, window=0):
        self.window = window
        self.count = 0
        self.capacity = 0
        self.storage = None

    def append(self, bank):
        cols = bank.fields()
        size = bank.value.shape[1]
        if not size and self.storage is None:
            return bank
        if self.window:
            width = self.window
            if self.storage is None:
                self.storage = tuple(t.new_empty((1, 2 * width, *t.shape[2:])) if t is not None else None for t in cols)
            length = min(size, width)
            start = (self.count + size - length) % width
            split = min(length, width - start)
            for store, val in zip(self.storage, cols, strict=True):
                if store is None or not length:
                    continue
                piece = val[:, -length:]
                for offset in (0, width):
                    store[:, offset + start:offset + start + split].copy_(piece[:, :split])
                    store[:, offset:offset + length - split].copy_(piece[:, split:])
            self.count += size
            keep = min(self.count, width)
            begin = (self.count - keep) % width
            return _Bank(*(x[:, begin:begin + keep] if x is not None else None for x in self.storage))
        if self.count + size > self.capacity:
            self.capacity = max(16, self.count + size, 2 * self.capacity)
            storage = tuple(x.new_empty((1, self.capacity, *x.shape[2:])) if x is not None else None for x in cols)
            if self.storage is not None:
                for new, old in zip(storage, self.storage, strict=True):
                    if new is not None:
                        new[:, :self.count].copy_(old[:, :self.count])
            self.storage = storage
        for saved, new in zip(self.storage, cols, strict=True):
            if saved is not None:
                saved[:, self.count:self.count + size].copy_(new)
        self.count += size
        return _Bank(*(x[:, :self.count] if x is not None else None for x in self.storage))


@dataclass
class GSMCache:
    """Mutable, single-request inference state. The companion owns its lifetime.

    Each Encoder layer has a raw ring. All Decoder layers read one ring.
    Encoder owners keep archives and incomplete compression groups, and
    Engram keeps a short text tail. A failed forward invalidates the cache.
    """

    model_identity: int
    indexer_feedback: bool
    encoder_windows: dict[int, _CacheBank]
    decoder_window: _CacheBank
    length: int = 0
    archives: dict = field(default_factory=dict)
    pending_groups: dict = field(default_factory=dict)
    engram_tail: tuple[Tensor, Tensor] | None = None
    previous_hidden: Tensor | None = None  # Raw folded feedback source, before shared RMSNorm.
    last_document: Tensor | None = None
    last_rope: Tensor | None = None
    usable: bool = True
    inference_mode: bool = False


@dataclass
class GSMOutput:
    logits: Tensor | None
    hidden: Tensor
    indexer_loss: Tensor
    loss: Tensor | None = None
    nll: Tensor | None = None
    cache: GSMCache | None = None


def build_engram_token_map(tokenizer_dir, vocab_size=None, *, expected_sha256=None):
    """Build the pinned DSv4.1-Flash map from a local Rust tokenizer.

    By default use the tokenizer's vocabulary size. Model IDs reserved beyond
    its vocabulary are represented by -1 in the returned tensor.
    """
    from tokenizers import Regex, normalizers
    from transformers import AutoTokenizer

    frontend = AutoTokenizer.from_pretrained(Path(tokenizer_dir), use_fast=True, local_files_only=True)
    if not frontend.is_fast:
        raise ValueError("Engram needs the fast tokenizer used in the original experiment")
    # AutoTokenizer can adjust its Rust backend after loading tokenizer.json.
    # The experiment hashes this effective backend instead of the raw file.
    tokenizer = frontend.backend_tokenizer
    if expected_sha256 and sha256(tokenizer.to_str().encode()).hexdigest() != expected_sha256:
        raise ValueError("Tokenizer backend differs from the frozen experiment")
    sentinel = "\ue000"
    normalize = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(),
        normalizers.Lowercase(), normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel), normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    size = len(frontend)
    if vocab_size is None:
        vocab_size = size
    if type(vocab_size) is not int or vocab_size < size:
        raise ValueError("Model vocabulary size must be an integer at least as large as the tokenizer")
    keys, mapping = {}, []
    for token_id in range(size):
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        key = tokenizer.id_to_token(token_id) if "\ufffd" in text else normalize.normalize_str(text) or text
        mapping.append(keys.setdefault(key, len(keys)))
    return torch.tensor(mapping + [-1] * (vocab_size - size), dtype=torch.long)


def _engram_layout(layers, bucket_start, compressed_vocab_size, max_ngram_size, n_heads):
    import numpy as np

    used, mods, multipliers = set(), [], []
    bound = max(1, ((2**63 - 1) // compressed_vocab_size) // 2)
    for layer in layers:
        row = []
        for _ in range(max_ngram_size - 1):
            candidate = bucket_start
            for _ in range(n_heads):
                while candidate in used or any(candidate % p == 0 for p in range(2, isqrt(candidate) + 1)):
                    candidate += 1
                used.add(candidate)
                row.append(candidate)
                candidate += 1
        mods.append(row)
        rng = np.random.default_rng(10007 * layer)
        multipliers.append((2 * rng.integers(0, bound, max_ngram_size, dtype=np.int64) + 1).tolist())
    return torch.tensor(mods, dtype=torch.long), torch.tensor(multipliers, dtype=torch.long)


class _EngramLayer(nn.Module):
    def __init__(self, cfg, rows, layer_id):
        super().__init__()
        gen = torch.Generator().manual_seed(cfg.seed + 10007 * layer_id)
        table = torch.empty(rows, cfg.engram_head_dim, dtype=cfg.storage_dtype)
        nn.init.normal_(table, std=cfg.init_std, generator=gen)
        self.embed = nn.Embedding(rows, cfg.engram_head_dim, _weight=table)
        readout_dim = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads * cfg.engram_head_dim
        with torch.device("meta"):
            self.wkv = nn.Linear(readout_dim, (cfg.hc_mult + 1) * cfg.dim, bias=False, dtype=cfg.storage_dtype)
        weight = torch.empty(self.wkv.weight.shape, dtype=cfg.storage_dtype)
        nn.init.normal_(weight, std=cfg.init_std, generator=gen)
        self.wkv.weight = nn.Parameter(weight)
        self.q_weight = nn.Parameter(torch.ones(cfg.hc_mult, cfg.dim, dtype=cfg.storage_dtype))
        self.k_weight = nn.Parameter(torch.ones_like(self.q_weight))
        self.eps = cfg.norm_eps

    def _readout(self, hidden, hash_ids):
        # Native Engram readout formula from engram_readout.py, in PyTorch.
        copies, dim = hidden.shape[-2:]
        projected = self.wkv(self.embed(hash_ids).flatten(-2))
        key, value = projected.split((copies * dim, dim), dim=-1)
        key = key.float().unflatten(-1, (copies, dim))
        h = hidden.float()
        weight = self.q_weight.float() * self.k_weight.float()
        rstd = torch.rsqrt(h.square().mean(-1) + self.eps) * torch.rsqrt(key.square().mean(-1) + self.eps)
        score = (h * weight * key).sum(-1) * rstd * dim**-0.5
        gate = torch.sigmoid(torch.copysign(score.abs().clamp_min(1e-6).sqrt(), score))
        return gate[..., None] * value.float().unsqueeze(-2)

    def forward(self, hidden, hash_ids, active, rows=None):
        if rows is None:
            update = self._readout(hidden, hash_ids).masked_fill(~active[..., None, None], 0)
            return (hidden.float() + update).to(hidden.dtype)
        if not rows.numel():
            return hidden
        # Multimodal batches reuse this row list at every site. Only text rows
        # enter the embedding and WKV GEMM. The dense text path avoids compaction.
        flat = hidden.flatten(0, 1)
        text_hidden = flat.index_select(0, rows)
        update = self._readout(text_hidden, hash_ids.flatten(0, 1).index_select(0, rows))
        updated = (text_hidden.float() + update).to(hidden.dtype)
        return flat.index_copy(0, rows, updated).view_as(hidden)


class _Engram(nn.Module):
    def __init__(self, cfg, token_map):
        super().__init__()
        if token_map is None:
            raise ValueError("Build and pass the original tokenizer's Engram map or load it from a checkpoint")
        mapping = torch.as_tensor(token_map, dtype=torch.long, device="cpu").contiguous().clone()
        if (mapping.shape != (cfg.vocab_size,) or (mapping < -1).any()
                or mapping[cfg.engram_pad_id] < 0):
            raise ValueError("Engram map must cover model IDs and map the configured pad token")
        ids = mapping[mapping >= 0].unique()
        if not torch.equal(ids, torch.arange(ids.numel())):
            raise ValueError("Compressed vocabulary IDs must be contiguous from zero")
        if cfg.engram_compressed_vocab_size is not None and cfg.engram_compressed_vocab_size != ids.numel():
            raise ValueError("Engram token map differs from the configured compressed vocabulary size")
        self.max_ngram_size = cfg.engram_max_ngram_size
        self.n_heads = cfg.engram_n_heads
        moduli, multipliers = _engram_layout(cfg.engram_layers, cfg.engram_bucket_start, ids.numel(),
                                            self.max_ngram_size, self.n_heads)
        rows = tuple(moduli.sum(1).tolist())
        if cfg.engram_num_embeddings is not None and cfg.engram_num_embeddings != rows:
            raise ValueError("Engram table sizes do not match the unpadded rows derived from the hash buckets")
        self.pad_code = int(mapping[cfg.engram_pad_id])
        self.layer_index = {i: n for n, i in enumerate(cfg.engram_layers)}
        self.register_buffer("token_map", mapping)
        self.register_load_state_dict_pre_hook(self._verify_checkpoint_map)
        self.register_buffer("moduli", moduli, persistent=False)
        self.register_buffer("offsets", moduli.cumsum(1) - moduli, persistent=False)
        self.register_buffer("multipliers", multipliers, persistent=False)
        self.layers = nn.ModuleDict({
            str(i): _EngramLayer(cfg, size, i)
            for i, size in zip(cfg.engram_layers, rows, strict=True)
        })

    def _verify_checkpoint_map(self, module, state_dict, prefix, *_):
        saved = state_dict.get(prefix + "token_map")
        if saved is not None and not torch.equal(saved.to(self.token_map.device), self.token_map):
            raise ValueError("Construct the model with the checkpoint's Engram token map before loading weights")

    @torch.no_grad()
    def hash(self, ids, pos, text, tail=None):
        # Python/PyTorch fallback for the native XOR/prime address kernel. Hash
        # once per call outside block recomputation and share across both passes.
        safe_ids = ids.masked_fill(~(text & pos.valid), 0)
        codes = self.token_map.index_select(0, safe_ids.flatten()).reshape_as(ids)
        active = text & pos.valid & (codes >= 0)
        codes = codes.masked_fill(~active, -1)
        docs = pos.document
        prefix = 0
        if tail is not None:
            prefix = tail[0].shape[1]
            codes = torch.cat((tail[0], codes), dim=1)
            docs = torch.cat((tail[1], docs), dim=1)
        current = torch.arange(prefix, prefix + ids.shape[1], device=ids.device)
        blocked = ~active
        parts = []
        for shift in range(self.max_ngram_size):
            index = (current - shift).clamp_min(0)
            prev = codes[:, index]
            blocked = blocked | (current < shift) | (prev < 0) | (docs[:, index] != pos.document)
            product = prev.masked_fill(blocked, self.pad_code)[..., None] * self.multipliers[:, shift]
            if shift == 0:
                running = product
            else:
                running = running ^ product
                heads = slice((shift - 1) * self.n_heads, shift * self.n_heads)
                parts.append(running[..., None] % self.moduli[:, heads])
        keep = self.max_ngram_size - 1
        tail = codes[:, -keep:].clone(), docs[:, -keep:].clone()
        return torch.cat(parts, dim=-1) + self.offsets, active, tail


def _linear(in_dim, out_dim, dtype, std, *, zero=False):
    layer = nn.Linear(in_dim, out_dim, bias=False, dtype=dtype)
    if zero:
        nn.init.zeros_(layer.weight)
    else:
        nn.init.normal_(layer.weight, std=std)
    return layer


def _norm(x, module):
    # Python/PyTorch fallback for fused_rmsnorm and fused normalized projection.
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + module.eps) * module.weight.float()).to(x.dtype)


def _fold(h, pre):
    return (h.float() * pre[..., None]).sum(-2)


def _lift(x, copies):
    pre = x.new_zeros((*x.shape[:2], copies), dtype=torch.float32)
    pre[..., 0] = 1
    return x.unsqueeze(-2).expand(*x.shape[:2], copies, x.shape[-1]), pre


class _MHC(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.copies, self.iters = cfg.hc_mult, cfg.hc_sinkhorn_iters
        self.eps, self.norm_eps = cfg.hc_eps, cfg.norm_eps
        width = (2 + self.copies) * self.copies
        self.fn = nn.Parameter(torch.empty(width, cfg.dim * self.copies, dtype=torch.float32))
        self.scale = nn.Parameter(torch.full((3,), cfg.hc_scale_init, dtype=torch.float32))
        self.base = nn.Parameter(torch.zeros(width, dtype=torch.float32))
        nn.init.normal_(self.fn, std=cfg.init_std)

    def forward(self, hidden):
        # Python/PyTorch fallback for fused_hc_backward.FusedHC and the
        # normalized mHC GEMM. Keep the native FP32 Sinkhorn normalization order.
        n = self.copies
        x = hidden.flatten(-2).float()
        mixed = F.linear(x, self.fn) * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)
        pre = torch.sigmoid(mixed[..., :n] * self.scale[0] + self.base[:n]) + self.eps
        post = 2 * torch.sigmoid(mixed[..., n:2*n] * self.scale[1] + self.base[n:2*n])
        comp = (mixed[..., 2*n:] * self.scale[2] + self.base[2*n:]).unflatten(-1, (n, n))
        comp = comp.softmax(-1) + self.eps
        comp = comp / (comp.sum(-2, keepdim=True) + self.eps)
        for _ in range(self.iters - 1):
            comp = comp / (comp.sum(-1, keepdim=True) + self.eps)
            comp = comp / (comp.sum(-2, keepdim=True) + self.eps)
        return pre, post, comp

    @staticmethod
    def update(x, residual, post, comp):
        # Python/PyTorch fallback for fused_hc.hc_post and hc_cast_fusion.PostCast.
        mixed = torch.einsum("bsij,bsid->bsjd", comp, residual.float())
        return (mixed + post[..., None] * x.float().unsqueeze(-2)).to(residual.dtype)


def _phase(rope, freq):
    # 1D for text. THW support uses the native interleaving of rotary pairs.
    if rope.ndim == 3:
        axes = torch.arange(freq.numel(), device=rope.device) % 3
        angle = rope.index_select(-1, axes).float() * freq
    else:
        angle = rope.float()[..., None] * freq
    return torch.polar(torch.ones_like(angle), angle)


def _rope_frequency(cfg, theta, *, compressed):
    width = cfg.rope_head_dim
    bands = torch.arange(width // 2, dtype=torch.float32)
    base = theta ** (-2 * bands / width)
    if not compressed or cfg.rope_factor == 1:
        return base

    def corrected_band(rotations):
        return width * log(cfg.original_seq_len / (rotations * 2 * pi)) / (2 * log(theta))

    low = max(floor(corrected_band(cfg.beta_fast)), 0)
    high = min(ceil(corrected_band(cfg.beta_slow)), width - 1)
    ramp = ((bands - low) / max(high - low, 1e-3)).clamp(0, 1)
    return base * (1 - ramp) + base / cfg.rope_factor * ramp


def _main_phase(cfg, phase):
    # Keep the original frequency pairs and their THW axes when shortening
    # the main suffix. The Indexer still uses the complete phase.
    return phase[..., -(cfg.main_rope_dim // 2):]


def _rotate(x, phase):
    # Python/PyTorch fallback for industrial_gsm.fused_rope.rotate.
    width = phase.shape[-1] * 2
    z = torch.view_as_complex(x[..., -width:].float().unflatten(-1, (-1, 2)).contiguous())
    if x.ndim == 4:
        phase = phase.unsqueeze(-2)
    y = torch.view_as_real(z * phase).flatten(-2).to(x.dtype)
    return torch.cat((x[..., :-width], y), dim=-1)


def _take(rows, indices):
    b = torch.arange(rows.shape[0], device=rows.device)
    return rows[b.view(-1, *([1] * (indices.ndim - 1))), indices.clamp_min(0)]


def _window_indices(pos, width, offset, full_length):
    # Python/PyTorch fallback for the cached decoder window metadata. Raw banks
    # are consecutive physical sources; document checks stay separate from RoPE.
    n = min(width, full_length)
    target = pos.source[..., None] + torch.arange(1 - n, 1, device=pos.source.device)
    if offset:
        start = full_length - n
        legal = (target >= start) & pos.valid[..., None]
        return (target - start).masked_fill(~legal, -1)
    bounded = target.clamp(0, full_length - 1)
    legal = ((target >= 0) & _take(pos.valid, bounded) & pos.valid[..., None]
             & (_take(pos.document, bounded) == pos.document[..., None]))
    return target.masked_fill(~legal, -1)


def _complete_groups(pos, ratio):
    # Python/PyTorch fallback for CompressionLayout. Compute complete
    # document-local groups once and reuse for every owner and feedback pass.
    groups = []
    offsets = torch.arange(1 - ratio, 1, device=pos.source.device)
    for docs, valid in zip(pos.document, pos.valid, strict=True):
        used = valid.nonzero().flatten()
        if used.numel() < ratio:
            groups.append(used.new_empty((0, ratio)))
            continue
        docs = docs[used]
        ordinal = torch.arange(used.numel(), device=used.device)
        start = F.pad(docs[1:] != docs[:-1], (1, 0), value=True)
        since_start = ordinal - torch.where(start, ordinal, 0).cummax(dim=0).values
        ends = ordinal[since_start % ratio == ratio - 1]
        groups.append(used[ends[:, None] + offsets])
    length = max(map(len, groups))
    lengths = pos.source.new_tensor([len(row) for row in groups])
    valid = torch.arange(length, device=pos.source.device)[None, :] < lengths[:, None]
    return torch.stack([F.pad(row, (0, 0, 0, length - len(row))) for row in groups]), valid


class _CompressedKV(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.ratio = cfg.compress_ratio
        self.wkv = _linear(cfg.dim, cfg.head_dim, torch.float32, cfg.init_std)
        self.wgate = _linear(cfg.dim, cfg.head_dim, torch.float32, cfg.init_std)
        self.norm = nn.RMSNorm(cfg.head_dim, eps=cfg.norm_eps, dtype=cfg.storage_dtype)
        self.wk = _linear(cfg.head_dim, cfg.index_head_dim, cfg.storage_dtype, cfg.init_std)
        self.k_norm = nn.RMSNorm(cfg.index_head_dim, eps=cfg.norm_eps, dtype=cfg.storage_dtype)

    def _encode(self, values, gates, phase):
        # Python/PyTorch fallback for segmented compressed KV gate/pool/norm/RoPE.
        pooled = (values * gates.softmax(dim=-2)).sum(dim=-2).to(self.norm.weight.dtype)
        pooled = _norm(pooled, self.norm)
        index_key = _norm(self.wk(pooled.detach()), self.k_norm)
        return _rotate(pooled, _main_phase(self.cfg, phase)), _rotate(index_key, phase)

    def forward(self, x, pos, phase, layout, cache, owner):
        value, gate = self.wkv(x.float()), self.wgate(x.float())
        if cache is not None and cache.length:
            pending = cache.pending_groups.pop(owner, None)
            anchor_phase, anchor = phase, pos.source
            if pending is not None:
                old_value, old_gate, anchor_phase, anchor = pending
                value = torch.cat((old_value, value), dim=1)
                gate = torch.cat((old_gate, gate), dim=1)
            if value.shape[1] < self.ratio:
                cache.pending_groups[owner] = (value, gate, anchor_phase, anchor)
                kv, index = x.new_empty((1, 0, self.wkv.out_features)), x.new_empty((1, 0, self.wk.out_features))
                bank = _Bank(kv, pos.source[:, :0], pos.source[:, :0], pos.document[:, :0], pos.valid[:, :0], index)
            else:
                kv, index = self._encode(value.unsqueeze(1), gate.unsqueeze(1), anchor_phase)
                bank = _Bank(kv, anchor, pos.source, pos.document, pos.valid, index)
            return cache.archives[owner].append(bank)

        groups, valid = layout
        anchor, ends = groups[..., 0], groups[..., -1]
        kv, index = self._encode(_take(value, groups), _take(gate, groups), _take(phase, anchor))
        bank = _Bank(kv, _take(pos.source, anchor), _take(pos.source, ends), _take(pos.document, anchor), valid, index)
        if cache is not None:
            cache.archives[owner] = _CacheBank()
            cache.archives[owner].append(bank)
            remainder = x.shape[1] % self.ratio
            if remainder:
                start = x.shape[1] - remainder
                cache.pending_groups[owner] = (value[:, start:].clone(), gate[:, start:].clone(),
                                               phase[:, start:start+1].clone(), pos.source[:, start:start+1].clone())
        return bank


class _Indexer(nn.Module):
    def __init__(self, cfg, layer):
        super().__init__()
        dim = cfg.index_n_heads * cfg.index_head_dim
        self.wq_b = _linear(cfg.q_lora_rank, dim, cfg.storage_dtype, cfg.init_std)
        self.weights_proj = _linear(cfg.dim, cfg.index_n_heads, cfg.storage_dtype, cfg.init_std)
        self.feedback = self.feedback_norm = self.feedback_up = None
        if cfg.indexer_feedback:
            # Match the experiment's insertion semantics. Adding the branch must
            # leave the common backbone's initialization unchanged.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(cfg.seed + 10007 * (layer + 1))
                self.feedback = _linear(cfg.dim, cfg.indexer_feedback_rank, cfg.storage_dtype, cfg.init_std)
                self.feedback_norm = nn.RMSNorm(cfg.indexer_feedback_rank, eps=cfg.norm_eps, dtype=cfg.storage_dtype)
                self.feedback_up = _linear(cfg.indexer_feedback_rank, dim, cfg.storage_dtype, cfg.init_std, zero=True)
        self.heads, self.head_dim = cfg.index_n_heads, cfg.index_head_dim

    def project(self, x, qr, phase, previous):
        # Keep the base student isolated from the backbone. Only the previous
        # token's feedback path carries KL gradients into the guide pass.
        iq = self.wq_b(qr.detach())
        if isinstance(previous, _FeedbackRows):
            flat = iq.flatten(0, 1)
            rows = previous.rows
            update = flat.index_select(0, rows) + self._feedback_projection(previous.hidden)
            iq = flat.index_copy(0, rows, update).view_as(iq)
        elif previous is not None:
            iq = iq + self._feedback_projection(previous)
        iq = _rotate(iq.unflatten(-1, (self.heads, self.head_dim)), phase)
        weights = self.weights_proj(x.detach()) * ((self.heads * self.head_dim) ** -0.5)
        return iq, weights

    def _feedback_projection(self, previous):
        reduced = self.feedback(previous.to(self.feedback.weight.dtype))
        return self.feedback_up(_norm(reduced, self.feedback_norm))


def _legal(pos, bank, lo, hi, first=0, last=None):
    return (pos.valid[:, lo:hi, None] & bank.valid[:, None, first:last]
            & (pos.document[:, lo:hi, None] == bank.document[:, None, first:last])
            & (pos.source[:, lo:hi, None] >= bank.complete[:, None, first:last]))


@torch.no_grad()
def _select_slots(cfg, pos, bank, iq, weights, reuse=None, changed=None, *, decoding=False, full_sequence=False):
    """Python/PyTorch fallback for tiled Indexer score and TopK kernels."""
    size = bank.value.shape[1]
    k = min(cfg.index_topk, size)
    if not k:
        return pos.source.new_empty((*pos.source.shape, 0))
    if size <= k:
        # Every legal key is selected. Skip q·k entirely in inference here.
        if decoding:
            return torch.arange(size, device=pos.source.device).view(1, 1, -1)
        return _all_legal_slots(pos, bank, 0, pos.source.shape[1], size, k)
    if iq is None or weights is None:
        raise ValueError("Indexer scores are needed when the archive exceeds TopK")
    count = pos.source.shape[1]
    output = reuse.clone() if reuse is not None else pos.source.new_empty((*pos.source.shape, k))
    first_query = 0
    if changed is not None:
        active_cols = changed.any(dim=0).nonzero().flatten()
        if not active_cols.numel():
            return output
        first_query = int(active_cols[0]) // cfg.query_tile * cfg.query_tile
    for lo in range(first_query, count, cfg.query_tile):
        hi = min(count, lo + cfg.query_tile)
        # Fresh banks are ordered by group completion. No packed document can
        # complete its i-th physical slot in fewer than i * ratio valid tokens.
        end = min(size, hi // cfg.compress_ratio) if full_sequence else size
        if end <= k:
            output[:, lo:hi] = _all_legal_slots(pos, bank, lo, hi, end, k)
            continue
        top_indices = top_scores = None
        for first in range(0, end, cfg.index_key_tile):
            last = min(end, first + cfg.index_key_tile)
            indices = torch.arange(first, last, device=pos.source.device).expand(*output[:, lo:hi].shape[:2], -1)
            score = (torch.einsum("bqhd,bkd->bqhk", iq[:, lo:hi], bank.index_key[:, first:last]).relu()
                     * weights[:, lo:hi, :, None]).sum(-2)
            score = score.masked_fill(~_legal(pos, bank, lo, hi, first, last), -torch.inf)
            if top_indices is not None:
                indices = torch.cat((top_indices, indices), dim=-1)
                score = torch.cat((top_scores, score), dim=-1)
            # Stable ties go to earlier physical slots. Maintain canonical
            # physical order before each merge, independently of future length.
            order = score.argsort(dim=-1, descending=True, stable=True)[..., :k]
            top_indices, canonical = indices.gather(-1, order).sort(-1)
            top_scores = score.gather(-1, order).gather(-1, canonical)
        selected = top_indices.masked_fill(~top_scores.isfinite(), size).sort(-1).values
        selected = selected.masked_fill(selected == size, -1)
        if changed is not None:
            selected = torch.where(changed[:, lo:hi, None], selected, reuse[:, lo:hi])
        output[:, lo:hi] = selected
    return output


def _all_legal_slots(pos, bank, lo, hi, end, width):
    slot = torch.arange(end, device=pos.source.device)
    selected = torch.where(_legal(pos, bank, lo, hi, 0, end), slot, end).sort(-1).values
    return F.pad(selected.masked_fill(selected == end, -1), (0, width - end), value=-1)


def _indexer_log_probs(iq, weights, key, slots):
    ik = _take(key, slots)
    student = (torch.einsum("bqhd,bqkd->bqhk", iq, ik).relu() * weights[..., None]).sum(-2).float()
    return student.masked_fill(slots < 0, -1e30).log_softmax(-1)


def _sparse_attention(cfg, q, sink, window, wi, archive, slots, iq, weights, *,
                      decoding=False, group_log_probs=None):
    """Selected history and windows share a softmax, with a zero-value sink.

    This is the PyTorch fallback for rotary_free_cuda attention and the
    detached indexed teacher. The existing RFV kernel specializes to
    128-wide Keys and 96-wide Values.
    """
    pieces, kl = [], q.new_zeros((), dtype=torch.float32)
    n = wi.shape[-1]
    for lo in range(0, q.shape[1], cfg.query_tile):
        hi = min(q.shape[1], lo + cfg.query_tile)
        ws = wi[:, lo:hi]
        # A valid single-token request reads the entire ordered ring directly.
        keys, valid = (window.unsqueeze(1) if decoding else _take(window, ws)), ws.ge(0)
        if slots is not None and slots.shape[-1]:
            chosen = slots[:, lo:hi]
            keys = torch.cat((keys, _take(archive.value, chosen)), dim=-2)
            valid = torch.cat((valid, chosen.ge(0)), dim=-1)
        # The sink has logit mass and contributes exactly zero value.
        keys = keys.float()
        score = torch.einsum("bqhd,bqkd->bqhk", q[:, lo:hi].float(), keys) * cfg.head_dim**-0.5
        score = score.masked_fill(~valid.unsqueeze(-2), -torch.inf)
        sink_slot = sink.float().view(1, 1, -1, 1).expand(*score.shape[:-1], 1)
        prob = torch.cat((score, sink_slot), dim=-1).softmax(-1)[..., :-1]
        pieces.append(torch.einsum("bqhk,bqkd->bqhd", prob, keys[..., :cfg.value_head_dim]).to(q.dtype))
        if (iq is not None or group_log_probs is not None) and slots is not None and slots.shape[-1]:
            with torch.no_grad():
                teacher = prob[..., n:].sum(-2)
                teacher = teacher / teacher.sum(-1, keepdim=True).clamp_min(1e-20)
            student = (group_log_probs[:, lo:hi] if group_log_probs is not None else
                       _indexer_log_probs(iq[:, lo:hi], weights[:, lo:hi], archive.index_key, chosen))
            kl = kl + (teacher * (teacher.clamp_min(1e-30).log() - student)).masked_fill(chosen < 0, 0).sum()
    return torch.cat(pieces, dim=1), kl


class _RawKV(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.wkv = _linear(cfg.dim, cfg.head_dim, cfg.storage_dtype, cfg.init_std)
        self.norm = nn.RMSNorm(cfg.head_dim, eps=cfg.norm_eps, dtype=cfg.storage_dtype)

    def forward(self, x, pos, phase, ring):
        value = _rotate(_norm(self.wkv(x.to(self.wkv.weight.dtype)), self.norm), phase)
        if ring is None:
            return value
        bank = _Bank(value, pos.source, pos.source, pos.document, pos.valid)
        decoding = ring.count > 0
        recent = ring.append(bank)
        return recent.value if decoding else value


class _SiTUExpert(nn.Module):
    def __init__(self, width, intermediate, cfg):
        super().__init__()
        self.gate_up = _linear(width, 2 * intermediate, cfg.storage_dtype, cfg.init_std)
        self.down = _linear(intermediate, width, cfg.storage_dtype, cfg.init_std)

    def forward(self, x):
        # PyTorch fallback for the fused SiTU-GLU kernel in gsm6b_ablation.latent_moe.
        gate, up = self.gate_up(x).float().chunk(2, dim=-1)
        activated = (4 * (gate / 4).tanh() * gate.sigmoid()) * (25 * (up / 25).tanh())
        return self.down(activated.to(x.dtype))


class _StableLatentMoE(nn.Module):
    """K3.1 expert computation and score-space Quantile Balancing."""

    def __init__(self, cfg):
        super().__init__()
        self.topk = cfg.n_activated_experts
        self.router = _linear(cfg.dim, cfg.n_routed_experts, torch.float32, cfg.init_std)
        self.register_buffer("routing_bias", torch.zeros(cfg.n_routed_experts, dtype=torch.float32))
        self.down_proj = _linear(cfg.dim, cfg.moe_latent_dim, cfg.storage_dtype, cfg.init_std)
        self.experts = nn.ModuleList(_SiTUExpert(cfg.moe_latent_dim, cfg.ffn_dim, cfg)
                                     for _ in range(cfg.n_routed_experts))
        self.routed_norm = nn.RMSNorm(cfg.moe_latent_dim, eps=cfg.moe_rms_eps, dtype=cfg.storage_dtype)
        self.up_proj = _linear(cfg.moe_latent_dim, cfg.dim, cfg.storage_dtype, cfg.init_std)
        # One wider GEMM implements the sum of full-width shared experts.
        self.shared_experts = _SiTUExpert(cfg.dim, cfg.ffn_dim * cfg.n_shared_experts, cfg)

    def _histogram_range(self, bins):
        bias = self.routing_bias.float()
        return bias.amin() - 1, (bias.amax() - bias.amin() + 2) / bins

    @torch.no_grad()
    def _accumulate_histogram(self, scores, cutoff, valid, histogram):
        # PyTorch fallback for the fused per-expert QB histogram scatter.
        bins = histogram.shape[-1]
        lo, width = self._histogram_range(bins)
        for begin in range(0, len(scores), 4096):
            rows = slice(begin, begin + 4096)
            required_bias = cutoff[rows] - scores[rows]
            index = ((required_bias - lo) / width).long().clamp_(0, bins - 1)
            count = valid[rows].to(histogram.dtype).expand(histogram.shape[0], -1)
            histogram.scatter_add_(1, index.T, count)

    @torch.no_grad()
    def update_bias(self, histogram):
        cumulative = histogram.cumsum(-1)
        experts = histogram.shape[0]
        target = cumulative[:, -1:] * self.topk
        rank = (target + experts - 1) // experts
        bucket = (cumulative < rank).sum(-1, keepdim=True)
        count = histogram.gather(-1, bucket)
        before = cumulative.gather(-1, bucket) - count
        fraction = ((target - before * experts) / (count.clamp_min(1) * experts)).clamp_(0, 1)
        lo, width = self._histogram_range(histogram.shape[-1])
        bias = lo + (bucket + fraction).flatten() * width
        self.routing_bias.copy_(torch.where(target[0] > 0, bias - bias.mean(), self.routing_bias))

    def forward(self, hidden, valid, histogram):
        x = hidden.flatten(0, 1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = F.linear(x.float(), self.router.weight.float()).sigmoid()
        with torch.no_grad():
            biased = scores + self.routing_bias.float()
            # The same tie order is used in training, prefill, and decoding.
            choices = biased.argsort(dim=-1, descending=True, stable=True)
            ids = choices[:, :self.topk]
            if histogram is not None:
                cutoff = biased.gather(-1, choices[:, self.topk:self.topk + 1])
                self._accumulate_histogram(scores, cutoff, valid.flatten(), histogram)
        weights = scores.gather(-1, ids)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)

        # PyTorch fallback for route permutation, grouped GEMM and expert combine.
        # Batch the routed rows per expert. Restore token/route order once before
        # reducing, so accumulation does not depend on expert execution order.
        latent = self.down_proj(x)
        routes = ids.flatten()
        order = routes.argsort(stable=True)
        counts = routes.bincount(minlength=len(self.experts)).tolist()
        packed = latent[order // self.topk]
        outputs = [expert(rows) for expert, rows in zip(self.experts, packed.split(counts), strict=True) if len(rows)]
        inverse = torch.empty_like(order)
        inverse.scatter_(0, order, torch.arange(len(order), device=order.device))
        selected = torch.cat(outputs)[inverse].unflatten(0, ids.shape)
        aggregate = (selected.float() * weights[..., None]).sum(1).to(latent.dtype)
        routed = self.up_proj(_norm(aggregate, self.routed_norm))
        return (routed.float() + self.shared_experts(x).float()).to(x.dtype).reshape_as(hidden)


class _Block(nn.Module):
    def __init__(self, cfg, layer):
        super().__init__()
        self.cfg, self.number = cfg, layer
        dtype = cfg.storage_dtype
        self.encoder = layer < cfg.encoder_layers
        self.compressed = self.encoder and bool(cfg.encoder_kv_layers) and layer >= cfg.encoder_kv_layers[0]
        self.attn_norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps, dtype=dtype)
        self.ffn_norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps, dtype=dtype)
        self.wq_a = _linear(cfg.dim, cfg.q_lora_rank, dtype, cfg.init_std)
        self.q_norm = nn.RMSNorm(cfg.q_lora_rank, eps=cfg.norm_eps, dtype=dtype)
        self.wq_b = _linear(cfg.q_lora_rank, cfg.n_heads * cfg.head_dim, dtype, cfg.init_std)
        self.sink = nn.Parameter(torch.zeros(cfg.n_heads, dtype=torch.float32))
        # Draw the old per-head layout so that narrowing O preserves the seed
        # stream and the initial weights of each retained channel.
        wo = torch.empty(cfg.o_groups, cfg.o_lora_rank, cfg.n_heads // cfg.o_groups, cfg.head_dim, dtype=dtype)
        nn.init.normal_(wo, std=cfg.init_std)
        self.wo_a = nn.Parameter(wo[..., :cfg.value_head_dim].contiguous().flatten(-2))
        self.wo_b = _linear(cfg.o_groups * cfg.o_lora_rank, cfg.dim, dtype, cfg.init_std)
        self.raw = _RawKV(cfg) if self.encoder else None
        owner = layer in cfg.encoder_kv_layers
        self.archive = _CompressedKV(cfg) if owner else None
        self.indexer = _Indexer(cfg, layer) if owner else None
        self.attn_hc, self.ffn_hc = _MHC(cfg), _MHC(cfg)
        self.moe = _StableLatentMoE(cfg) if cfg.n_routed_experts else None
        if self.moe is None:
            self.gate_up = _linear(cfg.dim, 2 * cfg.ffn_dim, dtype, cfg.init_std)
            self.down = _linear(cfg.ffn_dim, cfg.dim, dtype, cfg.init_std)

    def forward(self, h, pre, pos, phase, window_indices, layout, archive, slots, window, group_log_probs,
                *, cache, feedback, feedback_mask, old_slots, calculate_aux, replay_slots, moe_histogram):
        cfg = self.cfg
        decoding = cache is not None and cache.length > 0
        next_pre, post, comp = self.attn_hc(h)
        x = _norm(_fold(h, pre).to(self.wq_a.weight.dtype), self.attn_norm)
        qr = _norm(self.wq_a(x), self.q_norm)
        main_phase = _main_phase(cfg, phase)
        q = _rotate(self.wq_b(qr).unflatten(-1, (cfg.n_heads, cfg.head_dim)), main_phase)
        if self.raw is not None:
            ring = None if cache is None else cache.encoder_windows[self.number]
            window = self.raw(x, pos, main_phase, ring)
        iq = weights = None
        if self.archive is not None:
            archive = self.archive(x, pos, phase, layout, cache, self.number)
            size = archive.value.shape[1]
            if size and (calculate_aux or size > cfg.index_topk):
                iq, weights = self.indexer.project(x, qr, phase, feedback)
            if replay_slots:
                slots = replay_slots[0]
            else:
                slots = _select_slots(cfg, pos, archive, iq, weights, reuse=old_slots, changed=feedback_mask,
                                      decoding=decoding, full_sequence=not decoding)
                if replay_slots is not None:
                    replay_slots.append(slots)
            group_log_probs = None
            if cfg.indexer_group_supervision and calculate_aux and iq is not None:
                # The owner scores its selected support once. All consumers of
                # this archive and selection backpropagate into the same student.
                log_probs = []
                for start in range(0, q.shape[1], cfg.query_tile):
                    rows = slice(start, start + cfg.query_tile)
                    log_probs.append(_indexer_log_probs(iq[:, rows], weights[:, rows], archive.index_key, slots[:, rows]))
                group_log_probs = torch.cat(log_probs, dim=1)
        out, auxiliary = _sparse_attention(
            cfg, q, self.sink, window, window_indices, archive, slots,
            iq if calculate_aux and group_log_probs is None else None, weights if calculate_aux else None,
            decoding=decoding, group_log_probs=group_log_probs,
        )
        out = out.flatten(-2)
        grouped = out.unflatten(-1, (cfg.o_groups, -1))
        # Python/PyTorch fallback for industrial_gsm.grouped_low_rank_o.
        out = self.wo_b(torch.einsum("bsgd,god->bsgo", grouped, self.wo_a).flatten(-2))
        h = self.attn_hc.update(out, h, post, comp)
        ff_pre, post, comp = self.ffn_hc(h)
        weight = self.gate_up.weight if self.moe is None else self.moe.down_proj.weight
        x = _norm(_fold(h, next_pre).to(weight.dtype), self.ffn_norm)
        if self.moe is None:
            # PyTorch fallback for fused Dense SwiGLU in existing Dense checkpoints.
            gate, up = self.gate_up(x).float().chunk(2, dim=-1)
            z = F.silu(gate.clamp_max(cfg.swiglu_limit)) * up.clamp(-cfg.swiglu_limit, cfg.swiglu_limit)
            out = self.down(z.to(x.dtype))
        else:
            # The original invocation consumes this handle. Checkpoint replay
            # computes the same routing and never updates the histogram again.
            out = self.moe(x, pos.valid, moe_histogram.pop() if moe_histogram else None)
        h = self.ffn_hc.update(out, h, post, comp)
        return h, ff_pre, auxiliary, archive, slots, group_log_probs


class GroupedGSM(nn.Module):
    """GSM U with grouped Encoder archives, native Engram and optional shared-qr feedback."""

    def __init__(self, config: GSMConfig, engram_token_map=None):
        super().__init__()
        self.config = cfg = config
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg.seed)
            self.embedding = nn.Embedding(cfg.vocab_size, cfg.dim, dtype=cfg.storage_dtype)
            nn.init.normal_(self.embedding.weight, std=cfg.init_std)
            self.layers = nn.ModuleList(_Block(cfg, layer) for layer in range(cfg.total_layers))
            self.memory_norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps, dtype=cfg.storage_dtype)
            self.memory = _RawKV(cfg)
            self.final_norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps, dtype=cfg.storage_dtype)
            self.lm_head = _linear(cfg.dim, cfg.vocab_size, torch.float32, cfg.init_std)
        self.engram = _Engram(cfg, engram_token_map) if cfg.engram_layers else None
        boundaries = (*cfg.encoder_kv_layers, cfg.encoder_layers)
        self._indexer_group_sizes = {
            owner: stop - owner for owner, stop in zip(boundaries, boundaries[1:])
        } if cfg.indexer_group_supervision else {}
        self.register_buffer("base_freq", _rope_frequency(cfg, cfg.rope_theta, compressed=False), persistent=False)
        self.register_buffer("compress_freq", _rope_frequency(cfg, cfg.compress_rope_theta, compressed=True), persistent=False)
        self._moe_histograms = None

    @torch.no_grad()
    def load_pretrained_for_feedback(self, state_dict):
        """Start full-model mid-training from matching feedback-off weights.

        Call before creating the optimizer. The zero up-projections preserve
        the original function. The first KL update can train them, then the
        guide path can propagate a nonzero gradient into the backbone.
        """
        if not self.config.indexer_feedback:
            raise ValueError("Construct with indexer_feedback=True before loading weights for feedback training")
        weights = self.state_dict()
        new_names = {name for name in weights if ".indexer.feedback" in name}
        if set(state_dict) != set(weights) - new_names:
            raise ValueError("Expected matching standalone backbone weights with only feedback modules absent")
        if self.engram is not None and not torch.equal(
            state_dict["engram.token_map"].cpu(), self.engram.token_map.cpu()
        ):
            raise ValueError("Pretraining and feedback training must use the same Engram token map")
        self.load_state_dict(state_dict, strict=False)
        for layer in self.layers:
            if layer.indexer is not None:
                layer.indexer.feedback_up.weight.zero_()
        self.requires_grad_(True)

    def optimizer_groups(self, base_lr, **options):
        """Apply the configured LR multiplier to Engram table weights only."""
        tables = [] if self.engram is None else [layer.embed.weight for layer in self.engram.layers.values()]
        table_ids = {id(p) for p in tables}
        groups = [{"params": [p for p in self.parameters() if p.requires_grad and id(p) not in table_ids],
                   **options, "lr": base_lr}]
        if tables:
            groups.append({"params": tables, **options, "lr": base_lr * self.config.engram_lr_multiplier})
        return groups

    def begin_moe_step(self):
        """Start collecting QB statistics across the training microbatches."""
        cfg = self.config
        if not self.training or not cfg.n_routed_experts or self._moe_histograms is not None:
            raise RuntimeError("Begin a new QB step on a training model with Stable LatentMoE")
        self._moe_histograms = torch.zeros((cfg.total_layers, cfg.n_routed_experts, cfg.moe_qb_bins),
                                          device=self.embedding.weight.device, dtype=torch.int64)

    @torch.no_grad()
    def finish_moe_step(self, *, process_group=None, update=True):
        """Pool one logical step and commit the bias for the next forward.

        Call after all backward passes and the optimizer step. With DDP,
        supply the process group covering distinct training samples (world
        by default) and enable find_unused_parameters because a rank may
        route no tokens to an expert. Pass update=False to discard a skipped
        optimizer step. Save checkpoints between QB steps.
        """
        histograms = self._moe_histograms
        if histograms is None:
            raise RuntimeError("Call begin_moe_step before finishing a QB step")
        if update:
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(histograms, group=process_group)
            elif process_group is not None:
                raise RuntimeError("Initialize torch.distributed before passing a QB process group")
            for layer, histogram in zip(self.layers, histograms, strict=True):
                layer.moe.update_bias(histogram)
        self._moe_histograms = None

    def _positions(self, ids, docs, rope, valid, cache):
        previous = 0 if cache is None else cache.length
        supplied_docs, supplied_valid = docs is not None, valid is not None
        source = torch.arange(previous, previous + ids.shape[1], device=ids.device).expand_as(ids)
        if valid is None:
            valid = torch.ones_like(ids, dtype=torch.bool)
        if docs is None:
            docs = torch.zeros_like(ids) if not previous else cache.last_document.expand_as(ids)
        if (docs.shape != ids.shape or valid.shape != ids.shape or docs.dtype != torch.long
                or valid.dtype != torch.bool or docs.device != ids.device or valid.device != ids.device):
            raise ValueError("Provide token-aligned long document IDs and boolean validity")
        if rope is None:
            if not previous:
                rope = source
                if supplied_docs and cache is None:
                    starts = F.pad(docs[:, 1:] != docs[:, :-1], (1, 0), value=True)
                    rope = source - torch.where(starts, source, 0).cummax(dim=1).values
                if supplied_valid and cache is None:
                    rope = rope.masked_fill(~valid, 0)
            elif cache.last_rope.ndim == 2:
                rope = cache.last_rope + 1
            else:
                # Text occupies (p,p,p); callers can give explicit THW for
                # custom media continuation or a nondefault coordinate policy.
                rope = (cache.last_rope.amax(dim=-1, keepdim=True) + 1).expand_as(cache.last_rope)
        if rope.shape not in (ids.shape, (*ids.shape, 3)) or rope.dtype != torch.long or rope.device != ids.device:
            raise ValueError("Provide token-aligned long 1D or THW positions")
        if cache is not None:
            if (supplied_valid and not valid.all()) or (supplied_docs and not previous and not (docs == docs[:, :1]).all()):
                raise ValueError("A streaming cache holds one unpadded document")
            if previous and ((supplied_docs and not torch.equal(docs, cache.last_document))
                             or rope.ndim != cache.last_rope.ndim):
                raise ValueError("Keep the request document and rotary coordinate type during decoding")
        return _Positions(source, rope, docs, valid)

    def _run(self, h, pre, ctx, start, stop, *, cache=None, feedback=None, feedback_mask=None,
             reuse=None, guide_slots=None, calculate_aux=False, moe_histograms=None):
        """Share Encoder archives by group and one Decoder window across all Decoder layers."""
        cfg = self.config
        pos, geometry, layout, hashes, active, engram_rows = ctx
        base, compressed, raw_indices, memory_indices = geometry
        archive = slots = memory_window = group_log_probs = None
        consumers = 1
        aux = h.new_zeros((), dtype=torch.float32)
        for i in range(start, stop):
            layer = self.layers[i]
            if i == cfg.encoder_layers:
                memory = _fold(h, pre)
                x = _norm(memory, self.memory_norm)
                # Project once per Encoder pass, outside Decoder activation checkpoints.
                ring = None if cache is None else cache.decoder_window
                memory_window = self.memory(x, pos, _main_phase(cfg, compressed), ring)
                h, pre = _lift(memory, cfg.hc_mult)
                archive = slots = group_log_probs = None
                consumers = 1
            elif i in self._indexer_group_sizes:
                consumers = self._indexer_group_sizes[i]
            if hashes is not None and i in self.engram.layer_index:
                h = self.engram.layers[str(i)](h, hashes[:, :, self.engram.layer_index[i]], active, engram_rows)
            if i == cfg.total_layers - 1 and cfg.indexer_feedback_source == "last_block_input":
                # Exactly the streams and pre weights consumed by _Block.attn_norm,
                # including any Decoder entry lift and this layer's Engram update.
                if guide_slots is not None:
                    # The caller folds only the needed predecessor rows.
                    return h, pre, aux
                if cache is not None and cache.indexer_feedback:
                    # Materialize just one vector. The full last block below
                    # still supplies logits.
                    cache.previous_hidden = _fold(h[:, -1:], pre[:, -1:])
            phase = compressed if layer.compressed or not layer.encoder else base
            wi = raw_indices if layer.encoder else memory_indices
            args = (h, pre, pos, phase, wi, layout, archive, slots, memory_window, group_log_probs)
            options = dict(cache=cache, feedback=feedback, feedback_mask=feedback_mask,
                           old_slots=None if reuse is None else reuse.get(i), calculate_aux=calculate_aux,
                           replay_slots=None,
                           moe_histogram=None if moe_histograms is None else [moe_histograms[i]])
            if self.training and torch.is_grad_enabled() and i in cfg.checkpoint_layers:
                if layer.indexer is not None and cfg.replay_index_selection:
                    # Reuse the selected slots and recompute their differentiable scores.
                    options["replay_slots"] = []
                result = checkpoint(layer, *args, use_reentrant=False, **options)
            else:
                result = layer(*args, **options)
            h, pre, loss, archive, slots, group_log_probs = result
            if group_log_probs is not None and consumers != 1:
                loss = loss / consumers
            aux = aux + loss
            if guide_slots is not None and layer.indexer is not None:
                guide_slots[i] = slots
        return h, pre, aux

    def _feedback_mask(self, pos, labels, feedback_start):
        if feedback_start is None and labels is None:
            raise ValueError("Parallel feedback needs unshifted labels or a feedback_start boundary")
        if feedback_start is None:
            mask = labels.ne(-100)
        else:
            start = torch.as_tensor(feedback_start, device=pos.source.device)
            if start.dtype == torch.bool and start.shape == pos.source.shape:
                mask = start
            elif start.dtype == torch.long and start.shape in ((), (pos.source.shape[0],)):
                mask = pos.source >= start.reshape(-1, 1)
            else:
                raise ValueError("feedback_start must be a physical start index per row or a token-aligned mask")
        adjacent = ((pos.document[:, 1:] == pos.document[:, :-1]) & pos.valid[:, :-1])
        return mask & pos.valid & F.pad(adjacent, (1, 0), value=False)

    @staticmethod
    def _changed_history(pos, feedback_mask):
        # A masked-off row after an earlier answer can still read modified
        # hidden states in its document, even if it follows a padding hole.
        last_feedback = pos.source.masked_fill(~feedback_mask, -1).cummax(dim=-1).values
        last_document = _take(pos.document, last_feedback)
        return pos.valid & (last_feedback >= 0) & (last_document == pos.document)

    def _feedback_norm(self, x):
        x = x.float()
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.config.norm_eps)

    def _nll(self, hidden, targets):
        # Python/PyTorch fallback for fused_chunked_ce.token_losses. Avoid
        # projecting ignored rows or retaining full-sequence vocabulary logits.
        live = targets.ne(-100)
        features, gold = hidden[:, :-1][live], targets[live]
        if not gold.numel():
            return hidden.sum() * 0
        total = hidden.new_zeros((), dtype=torch.float32)

        def loss_chunk(x, y):
            return F.cross_entropy(self.lm_head(x.float()), y, reduction="sum")

        for x, y in zip(features.split(self.config.ce_chunk_size), gold.split(self.config.ce_chunk_size), strict=True):
            total = total + (checkpoint(loss_chunk, x, y, use_reentrant=False)
                             if torch.is_grad_enabled() else loss_chunk(x, y))
        return total / gold.numel()

    def forward(self, input_ids, *, document_ids=None, position_ids=None, valid_mask=None,
                text_mask=None, inputs_embeds=None, labels=None, feedback_start=None,
                cache=None, use_cache=False, indexer_feedback=None, project_logits=None,
                last_logits_only=False, compute_indexer_loss=None, last_hidden_only=False):
        """Forward packed sequences, or prefill/decode a single mutable cache.

        Labels are unshifted with -100 on ignored tokens. Feedback starts when
        the first response token is consumed. Its prediction uses the prompt
        alone. Token t reads only the valid same-document predecessor t-1.
        A boolean feedback_start mask also supports packed response spans.
        Distinct documents in a packed row use distinct document_ids.
        position_ids are 1D or THW; physical token order controls visibility.
        With labels, full logits are omitted by default and CE is chunked.
        Evaluation skips Indexer KL unless compute_indexer_loss is enabled.
        Training reads a no-feedback guide pass. Cache calls use one full
        prompt followed by single-token calls with the actual preceding state.
        last_hidden_only avoids folding the entire prefill residual at the
        end of a cached call when only the final token's state is requested.
        """
        cfg = self.config
        ids = input_ids
        if project_logits is None:
            project_logits = labels is None
        if ids.ndim != 2 or not ids.numel() or ids.dtype != torch.long or ids.device != self.embedding.weight.device:
            raise ValueError("input_ids must be nonempty [B, S] long IDs on the model device")
        active_feedback = cfg.indexer_feedback if indexer_feedback is None else indexer_feedback
        if type(active_feedback) is not bool or (active_feedback and not cfg.indexer_feedback):
            raise ValueError("Enable feedback modules in GSMConfig before selecting the feedback path")
        if last_hidden_only and not ((use_cache or cache is not None) and last_logits_only):
            raise ValueError("last_hidden_only requires a cache call with last_logits_only=True")
        if cache is not None or use_cache:
            if self.training or torch.is_grad_enabled() or ids.shape[0] != 1 or labels is not None or feedback_start is not None:
                raise ValueError("A cache requires eval/no_grad, one request and no training labels or boundary")
            if cache is None:
                cache = GSMCache(
                    id(self), active_feedback,
                    encoder_windows={i: _CacheBank(cfg.window_size) for i in range(cfg.encoder_layers)},
                    decoder_window=_CacheBank(cfg.memory_window),
                    inference_mode=torch.is_inference_mode_enabled(),
                )
            elif (not cache.usable or cache.model_identity != id(self)
                  or cache.indexer_feedback != active_feedback or ids.shape[1] != 1):
                raise ValueError("Use an intact cache from this model and the same feedback mode, one token at a time")
            elif cache.inference_mode and not torch.is_inference_mode_enabled():
                raise ValueError("Step an inference-mode cache inside torch.inference_mode()")
        offset = 0 if cache is None else cache.length
        if offset + ids.shape[1] > cfg.max_seq_len:
            raise ValueError("Sequence exceeds max_seq_len")
        pos = self._positions(ids, document_ids, position_ids, valid_mask, cache)
        if labels is not None and (labels.shape != ids.shape or labels.dtype != torch.long or labels.device != ids.device):
            raise ValueError("Labels must be [B, S] long on the same device as input_ids")
        compact_engram = text_mask is not None and not offset
        if text_mask is None:
            text_mask = torch.ones_like(ids, dtype=torch.bool)
        if text_mask.shape != ids.shape or text_mask.dtype != torch.bool or text_mask.device != ids.device:
            raise ValueError("text_mask must be an aligned boolean mask")
        emb = self.embedding(ids) if inputs_embeds is None else inputs_embeds
        if emb.shape != (*ids.shape, cfg.dim) or emb.device != ids.device:
            raise ValueError("inputs_embeds must be [B, S, dim] on the input device")
        if cache is not None:
            cache.usable = False
        shape = offset + ids.shape[1]
        geometry = (_phase(pos.rope, self.base_freq), _phase(pos.rope, self.compress_freq),
                    _window_indices(pos, cfg.window_size, offset, shape),
                    _window_indices(pos, cfg.memory_window, offset, shape))
        layout = _complete_groups(pos, cfg.compress_ratio) if cfg.encoder_kv_layers and not offset else None
        hashes = None
        text = pos.valid & text_mask
        if self.engram is not None:
            tail = None if cache is None else cache.engram_tail
            hashes, text, tail = self.engram.hash(ids, pos, text_mask, tail)
            if cache is not None:
                cache.engram_tail = tail
        engram_rows = text.flatten().nonzero().flatten() if compact_engram and hashes is not None else None
        ctx = pos, geometry, layout, hashes, text, engram_rows
        h, pre = _lift(emb.to(cfg.storage_dtype), cfg.hc_mult)
        calculate_aux = self.training if compute_indexer_loss is None else compute_indexer_loss
        moe_histograms = self._moe_histograms if self.training and torch.is_grad_enabled() else None
        if cache is not None or not active_feedback or not cfg.encoder_kv_layers:
            guide = self._feedback_norm(cache.previous_hidden) if active_feedback and offset else None
            h, pre, indexer = self._run(h, pre, ctx, 0, cfg.total_layers, cache=cache,
                                        feedback=guide, calculate_aux=calculate_aux, moe_histograms=moe_histograms)
        else:
            mask = self._feedback_mask(pos, labels, feedback_start)
            response_rows = mask.flatten().nonzero().flatten()
            if response_rows.numel():
                changed = self._changed_history(pos, mask)
                stem = cfg.encoder_kv_layers[0]
                h, pre, _ = self._run(h, pre, ctx, 0, stem, moe_histograms=moe_histograms)
                guide_slots = {}
                with nullcontext() if cfg.indexer_feedback_backprop else torch.no_grad():
                    g, mix, _ = self._run(h, pre, ctx, stem, cfg.total_layers, guide_slots=guide_slots)
                    prior = response_rows - 1
                    prev = _fold(g.flatten(0, 1).index_select(0, prior), mix.flatten(0, 1).index_select(0, prior))
                    guide = _FeedbackRows(response_rows, self._feedback_norm(prev))
                h, pre, indexer = self._run(h, pre, ctx, stem, cfg.total_layers,
                                            feedback=guide, feedback_mask=changed, reuse=guide_slots,
                                            calculate_aux=calculate_aux,
                                            moe_histograms=moe_histograms)
            else:
                h, pre, indexer = self._run(h, pre, ctx, 0, cfg.total_layers, calculate_aux=calculate_aux,
                                            moe_histograms=moe_histograms)
        hidden = _fold(h[:, -1:], pre[:, -1:]) if last_hidden_only else _fold(h, pre)
        loss = nll = logits = None
        aux = indexer / pos.valid.sum().clamp_min(1)
        normalized = None
        if labels is not None or project_logits:
            active_hidden = hidden[:, -1:] if labels is None and last_logits_only else hidden
            normalized = _norm(active_hidden.to(self.lm_head.weight.dtype), self.final_norm)
        if labels is not None:
            eligible = pos.valid[:, :-1] & pos.valid[:, 1:] & (pos.document[:, :-1] == pos.document[:, 1:])
            nll = self._nll(normalized, labels[:, 1:].masked_fill(~eligible, -100))
            loss = nll + cfg.indexer_loss_weight * aux
        if project_logits:
            features = normalized[:, -1:] if last_logits_only else normalized
            logits = self.lm_head(features.float())
        if cache is not None:
            cache.length = shape
            cache.last_rope = pos.rope[:, -1:].clone()
            cache.last_document = pos.document[:, -1:].clone()
            if active_feedback and cfg.indexer_feedback_source == "last_block_output":
                cache.previous_hidden = hidden[:, -1:].clone()
            cache.usable = True
        return GSMOutput(logits, hidden, aux, loss, nll, cache)
