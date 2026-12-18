# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/lantunes/CrystaLLM

"""CrystaLLM: a small GPT decoder-only transformer over CIF text."""

from __future__ import annotations

import collections
import math
from typing import Any
from typing import Dict
from typing import List
from typing import Mapping
from typing import Optional
from typing import Union

import numpy as np
import paddle
import paddle.nn.functional as F
from pymatgen.core import Composition
from pymatgen.core import Element

from ppmat.models.common.runtime import RuntimeMixin
from ppmat.models.common.runtime import runtime_boundary
from ppmat.models.crystallm.tokenizer import CIFTokenizer

IGNORE_INDEX = -1


class LayerNorm(paddle.nn.Layer):
    """Layer normalization with an optional bias."""

    def __init__(self, ndim: int, bias: bool):
        super().__init__()
        self.weight = paddle.create_parameter(
            [ndim],
            dtype="float32",
            default_initializer=paddle.nn.initializer.Constant(1.0),
        )
        self.bias = (
            paddle.create_parameter(
                [ndim],
                dtype="float32",
                default_initializer=paddle.nn.initializer.Constant(0.0),
            )
            if bias
            else None
        )

    def forward(self, input: paddle.Tensor) -> paddle.Tensor:
        return paddle.nn.functional.layer_norm(
            input, self.weight.shape, self.weight, self.bias, 1e-05
        )


class CausalSelfAttention(paddle.nn.Layer):
    """Multi-head causal self-attention over a sequence."""

    def __init__(self, n_embd: int, n_head: int, dropout: float, bias: bool):
        super().__init__()
        self.c_attn = paddle.nn.Linear(n_embd, 3 * n_embd, bias_attr=bias)
        self.c_proj = paddle.nn.Linear(n_embd, n_embd, bias_attr=bias)
        self.resid_dropout = paddle.nn.Dropout(dropout)
        self.n_head = n_head
        self.n_embd = n_embd
        self.dropout = dropout

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        B, T, C = x.shape
        q, k, v = paddle.split(self.c_attn(x), [self.n_embd] * 3, axis=2)
        # Paddle's scaled_dot_product_attention takes and returns (B, T, nh, hs);
        # torch's takes (B, nh, T, hs)
        q = q.reshape([B, T, self.n_head, C // self.n_head])
        k = k.reshape([B, T, self.n_head, C // self.n_head])
        v = v.reshape([B, T, self.n_head, C // self.n_head])
        # The dropout probability is handed to the attention op itself, so it
        # follows the configured value in every mode, eval included.
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.dropout, is_causal=True
        )
        y = y.reshape([B, T, C])  # re-assemble all head outputs side by side
        y = self.resid_dropout(self.c_proj(y))
        return y


def gelu(x: paddle.Tensor) -> paddle.Tensor:
    """Gaussian Error Linear Unit, as in GPT and BERT.

    Args:
        x: Input tensor.

    Returns:
        The activated tensor, with the same shape as the input.
    """
    return (
        0.5
        * x
        * (
            1.0
            + paddle.tanh(
                math.sqrt(2.0 / math.pi) * (x + 0.044715 * paddle.pow(x, 3.0))
            )
        )
    )


class MLP(paddle.nn.Layer):
    """Feed-forward block of the transformer."""

    def __init__(self, n_embd: int, dropout: float, bias: bool):
        super().__init__()
        self.c_fc = paddle.nn.Linear(n_embd, 4 * n_embd, bias_attr=bias)
        self.c_proj = paddle.nn.Linear(4 * n_embd, n_embd, bias_attr=bias)
        self.dropout = paddle.nn.Dropout(dropout)

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        x = self.c_fc(x)
        x = gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(paddle.nn.Layer):
    """Transformer block: causal self-attention and MLP with residuals."""

    def __init__(self, n_embd: int, n_head: int, dropout: float, bias: bool):
        super().__init__()
        self.ln_1 = LayerNorm(n_embd, bias=bias)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout, bias)
        self.ln_2 = LayerNorm(n_embd, bias=bias)
        self.mlp = MLP(n_embd, dropout, bias)

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class CrystaLLM(RuntimeMixin, paddle.nn.Layer):
    """GPT language model over CIF text.

    The module tree is ``transformer.{wte, wpe, h.<i>., ln_f}`` and the
    state dict keys follow it.

    The attention dropout probability is passed straight to
    ``paddle.nn.functional.scaled_dot_product_attention``, so it is applied
    whenever the model runs: in training, in evaluation and
    in sampling alike. It is not switched off by ``eval()``; set ``dropout``
    to 0 in the configuration to sample without attention dropout. The other
    dropout layers (embedding and residual) do follow the training flag.

    :meth:`_runtime_forward` is the compiled execution boundary: the training
    and evaluation forward and every step of :meth:`sample` run through it,
    while unpacking, input validation and the cross-entropy stay outside.
    Sampling on a compiled backend needs full-graph capture
    (``runtime_options={"cinn": {"full_graph": True}}``), because the default
    SOT capture compiles again for every new sequence length.

    Attributes:
        sample_output_format: The results carry CIF text, so the sampler
            writes them out instead of building structures.
        supports_num_atoms_sampling: The prompt carries the composition, so
            the atom types are needed; the atom count alone is not enough.

    Args:
        vocab_size: Number of tokens in the vocabulary.
        block_size: Maximum context length.
        n_layer: Number of transformer blocks.
        n_head: Number of attention heads.
        n_embd: Embedding width.
        dropout: Dropout probability.
        bias: Whether the linear and layer norm layers carry a bias.
        vocab: Optional vocabulary used by :meth:`sample`; the format is the
            one of :class:`CIFTokenizer`. Its size must equal ``vocab_size``.
        execution_backend: Runtime that executes the boundary, ``"eager"`` or
            a registered compiled backend such as ``"cinn"``.
        runtime_options: Options of each compiled backend, for example
            ``{"cinn": {"full_graph": True}}``.
    """

    sample_output_format = "cif"
    supports_num_atoms_sampling = False

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_layer: int,
        n_head: int,
        n_embd: int,
        dropout: float = 0.0,
        bias: bool = True,
        vocab: Optional[Union[Dict, List[str]]] = None,
        execution_backend: str = "eager",
        runtime_options: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ):
        super().__init__()
        self._init_runtime(execution_backend, runtime_options)
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd={n_embd} is not divisible by n_head={n_head}")
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        self.block_size = block_size
        self.tokenizer = CIFTokenizer(vocab) if vocab is not None else None
        if self.tokenizer is not None and self.tokenizer.vocab_size != vocab_size:
            raise ValueError(
                f"vocab_size={vocab_size} does not match the injected vocabulary "
                f"of size {self.tokenizer.vocab_size}"
            )

        self.transformer = paddle.nn.LayerDict(
            dict(
                wte=paddle.nn.Embedding(vocab_size, n_embd),
                wpe=paddle.nn.Embedding(block_size, n_embd),
                drop=paddle.nn.Dropout(dropout),
                h=paddle.nn.LayerList(
                    [Block(n_embd, n_head, dropout, bias) for _ in range(n_layer)]
                ),
                ln_f=LayerNorm(n_embd, bias=bias),
            )
        )
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                paddle.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    def _init_weights(self, module):
        if isinstance(module, paddle.nn.Linear):
            paddle.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                paddle.nn.init.zeros_(module.bias)
        elif isinstance(module, paddle.nn.Embedding):
            paddle.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @runtime_boundary(
        "forward",
        # Validation batches differ in their window count and sampling grows
        # the sequence by one token per step.
        dynamic_dims={"input_ids": (0, 1)},
    )
    def _runtime_forward(
        self, input_ids: paddle.Tensor, last_only: bool = False
    ) -> paddle.Tensor:
        return self._logits(input_ids, last_only=last_only)

    def _logits(self, idx: paddle.Tensor, last_only: bool = False) -> paddle.Tensor:
        pos = paddle.arange(0, idx.shape[1], dtype="int64").to(idx.place).unsqueeze(0)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        x = self.transformer.drop(x)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        x = x[:, [-1], :] if last_only else x
        # the token embeddings are tied to the output projection
        return paddle.matmul(x, self.transformer.wte.weight, transpose_y=True)

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Dict[str, paddle.Tensor]]:
        """Compute the next-token cross-entropy and logits of a batch.

        Args:
            batch: Dict with ``input_ids`` and ``labels``, each a numpy array
                or a tensor of shape ``[B, T]``. Positions whose label is -1
                are ignored. ``labels`` may be ``None`` or absent, in which
                case no loss is computed.

        Returns:
            ``{"loss_dict": {"loss": scalar}, "pred_dict": {"logits": [B, T,
            vocab_size]}}``; ``loss_dict`` is empty when ``labels`` is absent.
        """
        idx = self._as_ids(batch.get("input_ids"), "input_ids")
        if idx.ndim != 2:
            raise ValueError(f"input_ids must be 2-D, got shape {idx.shape}")
        if idx.shape[1] > self.block_size:
            raise ValueError(
                f"Cannot forward sequence of length {idx.shape[1]}, "
                f"block size is only {self.block_size}"
            )
        logits = self._runtime_forward(idx)
        result = {"loss_dict": {}, "pred_dict": {"logits": logits}}
        labels = batch.get("labels")
        if labels is None:
            return result
        labels = self._as_ids(labels, "labels")
        if labels.shape != idx.shape:
            raise ValueError(
                f"labels shape {labels.shape} != input_ids shape {idx.shape}"
            )
        loss = paddle.nn.functional.cross_entropy(
            logits.reshape([-1, logits.shape[-1]]),
            labels.reshape([-1, 1]),
            ignore_index=IGNORE_INDEX,
        )
        result["loss_dict"]["loss"] = loss
        return result

    @staticmethod
    def _as_ids(value: Any, name: str) -> paddle.Tensor:
        if value is None:
            raise ValueError(f"batch[{name!r}] must not be None")
        if not isinstance(value, paddle.Tensor):
            value = paddle.to_tensor(np.asarray(value))
        if value.dtype != paddle.int64:
            value = value.astype(paddle.int64)
        return value

    @staticmethod
    def _plain_id(value: Any) -> Any:
        # The default collator of the data loader hands numeric ids over as
        # tensors; results carry plain Python values.
        if isinstance(value, paddle.Tensor):
            return value.item()
        return value

    @paddle.no_grad()
    def sample(
        self,
        batch: Dict[str, Any],
        max_new_tokens: int = 3000,
        temperature: float = 1.0,
        top_k: int = 10,
        num_gens: int = 1,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Generate CIF text for a batch of prompts, one prompt at a time.

        Each generation samples token by token from the top-``top_k`` tokens
        at the given temperature, stops after two consecutive newlines, and is
        cut off after ``max_new_tokens`` tokens otherwise. The model is put in
        evaluation mode while sampling and its training flag is restored
        afterwards. Attention dropout still follows the configured value.

        Args:
            batch: Dict with ``prompt`` (a list of CIF strings) and ``id`` (a
                list of identifiers, one per prompt). Instead of ``prompt``
                and ``id``, it may carry ``structure_array`` with the atom
                types (atomic numbers) and their count ``num_atoms``; the
                prompt is then the ``data_`` line of their composition.
            max_new_tokens: Maximum number of tokens to generate per sample.
            temperature: Softmax temperature.
            top_k: Number of top tokens to sample from; ``None`` disables the
                filter.
            num_gens: Number of samples per prompt.

        Returns:
            ``{"result": [{"id": ..., "gen": k, "cif": text}, ...]}`` with
            ``k`` counting from 0; ``cif`` is the prompt followed by the
            generated text.

        Raises:
            ValueError: If the model was built without a vocabulary, if a
                prompt is empty, if an argument is out of range, or if a
                compiled backend is selected without full-graph capture.
        """
        if self.tokenizer is None:
            raise ValueError("sample() needs a vocabulary: build the model with vocab")
        compiled = self.execution_backend != "eager"
        full_graph = self.get_runtime_options(self.execution_backend).get("full_graph")
        if compiled and not full_graph:
            raise ValueError(
                "sample() needs full-graph capture on a compiled backend: set "
                "runtime_options={'cinn': {'full_graph': True}}. The default SOT "
                "capture compiles again for every new sequence length."
            )
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if top_k is not None and top_k < 1:
            raise ValueError(f"top_k must be >= 1 or None, got {top_k}")
        if num_gens < 1:
            raise ValueError(f"num_gens must be >= 1, got {num_gens}")
        if "prompt" not in batch and "structure_array" in batch:
            formula = self._composition_formula(batch["structure_array"])
            prompts, ids = ["data_" + formula], [formula]
        else:
            prompts = list(batch["prompt"])
            ids = [self._plain_id(value) for value in batch["id"]]
        if len(ids) != len(prompts):
            raise ValueError(f"got {len(prompts)} prompts but {len(ids)} ids")
        for prompt in prompts:
            if len(prompt) == 0:
                raise ValueError("prompts must not be empty")

        tokenizer = self.tokenizer
        results = []
        was_training = self.training
        self.eval()
        try:
            for prompt, identifier in zip(prompts, ids):
                idx = paddle.to_tensor(
                    [tokenizer.encode(tokenizer.tokenize_cif(prompt))], dtype="int64"
                )
                for k in range(num_gens):
                    out = self._generate(
                        idx, max_new_tokens, temperature=temperature, top_k=top_k
                    )
                    results.append(
                        {
                            "id": identifier,
                            "gen": k,
                            "cif": tokenizer.decode(out[0].tolist()),
                        }
                    )
        finally:
            self.train(was_training)
        return {"result": results}

    def _composition_formula(self, structure_array: Dict[str, Any]) -> str:
        """The formula of the composition in a ``structure_array``, such as
        ``Tl1Ru1O2F1``."""
        atom_types = self._as_ids(
            structure_array.get("atom_types"), "structure_array.atom_types"
        )
        num_atoms = self._as_ids(
            structure_array.get("num_atoms"), "structure_array.num_atoms"
        )
        if list(num_atoms.shape) != [1] or len(atom_types) != int(num_atoms[0]):
            raise ValueError(
                f"got {atom_types.shape[0]} atom types but num_atoms is "
                f"{num_atoms.tolist()}"
            )
        counts = collections.Counter(Element.from_Z(z).symbol for z in atom_types)
        return Composition(counts).formula.replace(" ", "")

    def _generate(
        self,
        idx: paddle.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> paddle.Tensor:
        """Continue a sequence of ids for up to ``max_new_tokens`` steps."""
        newline_id = self.tokenizer.token_to_id["\n"]
        prev_id = None
        for _ in range(max_new_tokens):
            if idx.shape[1] <= self.block_size:
                idx_cond = idx
            else:
                idx_cond = idx[:, -self.block_size :]
            logits = self._runtime_forward(idx_cond, last_only=True)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = paddle.topk(logits, min(top_k, logits.shape[-1]))
                logits[logits < v[:, [-1]]] = -float("Inf")
            probs = F.softmax(logits, axis=-1)
            idx_next = paddle.multinomial(probs, num_samples=1)
            idx = paddle.cat((idx, idx_next), axis=1)
            next_id = idx_next.item()
            if prev_id is not None and prev_id == newline_id and next_id == newline_id:
                break
            prev_id = idx_next.item()
        return idx
