from dataclasses import dataclass

MODEL = "google/gemma-4-31B-it"
REVISION = "842da3794eaa0b77d5f08bae87a17459d91ff475"


PROPOSAL_WIDTHS = (1, 4, 8, 16, 32)


def proposal_shape(n, depth):
    width = next((k for k in PROPOSAL_WIDTHS if k >= n), 64)
    rows = 32 if width <= 8 else 64
    return width, min(depth, rows // n - 1) if 0 < n <= PROPOSAL_WIDTHS[-1] else 0


@dataclass(frozen=True)
class Gemma:
    hidden: int = 5376
    intermediate: int = 21504
    heads: int = 32
    local_heads: int = 16
    global_heads: int = 4
    local_dim: int = 256
    global_dim: int = 512
    window: int = 1024
    vocab: int = 262144
    groups: int = 10
    locals_per_group: int = 5

    @property
    def layer_types(self):
        return ((False,) * self.locals_per_group + (True,)) * self.groups

    def head_size(self, full):
        return self.global_dim if full else self.local_dim

    def kv_heads(self, full):
        return self.global_heads if full else self.local_heads

    def kv_width(self, full):
        return self.kv_heads(full) * self.head_size(full)

    def projections(self, full):
        query = self.heads * self.head_size(full)
        return (
            (query + (1 if full else 2) * self.kv_width(full), self.hidden),
            (self.hidden, query),
            (self.intermediate * 2, self.hidden),
            (self.hidden, self.intermediate),
        )

    @property
    def matrix_bytes(self):
        return sum(
            n * k for full in self.layer_types for n, k in self.projections(full)
        )

    @property
    def embedding_bytes(self):
        return 2 * self.hidden * self.vocab

    @property
    def auxiliary_bytes(self):
        return 4 * (
            self.hidden
            + sum(
                4 * self.hidden
                + 2 * self.head_size(full)
                + 1
                + sum(n for n, _ in self.projections(full))
                for full in self.layer_types
            )
        )

    def check_config(self, config):
        if config.get("model_type", "gemma4") != "gemma4":
            raise ValueError("model_type must be gemma4")
        text = config["text_config"]
        expected = {
            "hidden_size": self.hidden,
            "intermediate_size": self.intermediate,
            "num_attention_heads": self.heads,
            "num_key_value_heads": self.local_heads,
            "num_global_key_value_heads": self.global_heads,
            "head_dim": self.local_dim,
            "global_head_dim": self.global_dim,
            "sliding_window": self.window,
            "vocab_size": self.vocab,
            "num_hidden_layers": len(self.layer_types),
            "layer_types": [
                "full_attention" if f else "sliding_attention" for f in self.layer_types
            ],
            "attention_k_eq_v": True,
            "attention_bias": False,
            "enable_moe_block": False,
            "tie_word_embeddings": True,
            "num_kv_shared_layers": 0,
            "hidden_activation": "gelu_pytorch_tanh",
            "final_logit_softcapping": 30.0,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 262144,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1e6,
                    "rope_type": "proportional",
                },
                "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"},
            },
        }
        for field, value in expected.items():
            if text.get(field) != value:
                raise ValueError(f"incompatible {field}: {text.get(field)}")


@dataclass(frozen=True)
class Layout:
    local: int
    full: int
    cache: str = "fp8"
    model: Gemma = Gemma()
    compact: bool = False
    context: int | None = None

    def __post_init__(self):
        if self.cache not in ("fp8", "bf16"):
            raise ValueError("cache must be fp8 or bf16")
        if any(n <= 0 or n % 128 for n in (self.local, self.full)):
            raise ValueError("both pools must have a positive multiple of 128 tokens")

        if self.extent < self.full or self.extent > 262144 or self.extent % 128:
            raise ValueError(
                "context must cover the global pool in multiples of 128 up to 262144"
            )

    @property
    def extent(self):
        return self.full if self.context is None else self.context

    @property
    def host_cache_bytes(self):
        row = (
            self.model.global_dim + 2
            if self.cache == "fp8"
            else self.model.global_dim * 2
        )
        return (
            (self.extent - self.full)
            * 2
            * self.model.global_heads
            * self.model.groups
            * row
        )

    def _heads(self, full):
        return (
            (self.full if full else self.local)
            * self.model.layer_types.count(full)
            * self.model.kv_heads(full)
            * 2
        )

    @property
    def payload_bytes(self):
        width = 1 if self.cache == "fp8" else 2
        return width * sum(
            self._heads(f) * self.model.head_size(f) for f in (False, True)
        )

    @property
    def cache_bytes(self):
        scales = (
            2 * sum(self._heads(f) for f in (False, True)) if self.cache == "fp8" else 0
        )
        return self.payload_bytes + scales

    @property
    def required_bytes(self):
        m = self.model
        head = (m.hidden + 4) * m.vocab if self.compact else m.embedding_bytes
        return m.matrix_bytes + m.auxiliary_bytes + head + self.cache_bytes

    def check(self, available):
        spare = available - self.required_bytes
        if spare < 0:
            raise MemoryError(
                f"weights and cache exceed available memory by {-spare} bytes before scratch space"
            )
        return spare
