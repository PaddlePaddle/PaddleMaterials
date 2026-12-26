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

from __future__ import annotations

import functools
import json
import os

from ppmat.utils import download

# Element ids used by the released LiFlow universal weights. Row ``i`` of the
# ``atom_embedding`` table belongs to ``LIFLOW_UNIVERSAL_ATOMIC_NUMBERS[i]``.
# This atomic-number table ordered by embedding row is the inverse of the
# published ``element_index`` mapping (atomic number -> embedding row), so the
# order must not be changed without re-checking the checkpoint.
LIFLOW_UNIVERSAL_ATOMIC_NUMBERS = (
    1,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
    34,
    35,
    37,
    38,
    39,
    40,
    41,
    42,
    44,
    45,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
    55,
    56,
    57,
    58,
    59,
    60,
    62,
    63,
    64,
    65,
    66,
    67,
    68,
    69,
    71,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    79,
    80,
    81,
    82,
    83,
    90,
    91,
    92,
)

VOCAB_REGISTRY = {
    "gegnn_binary_activity": "https://paddle-org.bj.bcebos.com/paddlematerials/assets/vocabs/gegnn_binary_activity_vocab.json",
    "infgcn_md17": "https://paddle-org.bj.bcebos.com/paddlematerials/assets/vocabs/infgcn_md17.json",
    "infgcn_qm9": "https://paddle-org.bj.bcebos.com/paddlematerials/assets/vocabs/infgcn_qm9.json",
    "infgcn_mp": "https://paddle-org.bj.bcebos.com/paddlematerials/assets/vocabs/infgcn_mp.json",
    "infgcn_omol25": "https://paddle-org.bj.bcebos.com/paddlematerials/assets/vocabs/infgcn_omol25.json",
    "diffnmr_msdnmr_nless15": "https://paddle-org.bj.bcebos.com/paddlematerials/assets/vocabs/diffnmr_msdnmr_nless15.json",
}

VOCAB_MD5_REGISTRY = {
    "gegnn_binary_activity": "e1ce9d374b655342b3d5add125f14004",
    "infgcn_md17": "1bcbc1e4e67c3da8e59ff8eeb49380eb",
    "infgcn_qm9": "ec80669b0653c6c03d9019481d8a53e0",
    "infgcn_mp": "43be5eaad8204401be0264ca513d78f2",
    "infgcn_omol25": "e72c2df22f3dc79ea9c62b9d7418180b",
    "diffnmr_msdnmr_nless15": "1a7e77ea68380ed44ae2dc16b544ec50",
}


def _finalize_vocab(vocabularies: dict) -> dict:
    """Normalise one vocabulary package into the in-memory representation."""

    result = {}
    for role, vocab_cfg in vocabularies.items():
        vocab_cfg = dict(vocab_cfg)
        tokens = vocab_cfg["tokens"]
        if vocab_cfg["type"] == "element":
            symbols = [token["value"] for token in tokens]
            atomic_numbers = [int(token["atomic_number"]) for token in tokens]
            vocab_cfg["tokens"] = symbols
            vocab_cfg["token_to_id"] = {
                symbol: index for index, symbol in enumerate(symbols)
            }
            vocab_cfg["id_to_token"] = dict(enumerate(symbols))
            vocab_cfg["atomic_number_to_id"] = {
                atomic_number: index
                for index, atomic_number in enumerate(atomic_numbers)
            }
            vocab_cfg["id_to_atomic_number"] = dict(enumerate(atomic_numbers))
        else:
            vocab_cfg["token_to_id"] = {
                token: index for index, token in enumerate(tokens)
            }
            vocab_cfg["id_to_token"] = dict(enumerate(tokens))
        result[role] = vocab_cfg
    return result


def _build_liflow_universal_vocab() -> dict:
    """Build the element vocabulary used by the released LiFlow weights."""

    from ase.data import chemical_symbols

    symbols = [chemical_symbols[z] for z in LIFLOW_UNIVERSAL_ATOMIC_NUMBERS]
    return _finalize_vocab(
        {
            "atom": {
                "type": "element",
                "num_embeddings": len(symbols),
                "tokens": [
                    {"value": symbol, "atomic_number": atomic_number}
                    for symbol, atomic_number in zip(
                        symbols, LIFLOW_UNIVERSAL_ATOMIC_NUMBERS
                    )
                ],
            }
        }
    )


VOCAB_BUILDERS = {
    "liflow_universal": _build_liflow_universal_vocab,
}


def build_vocab(
    name,
) -> dict | None:
    """Build a vocabulary package.

    ``name`` may be:

    - ``None`` for models without an explicit vocabulary;
    - a key of :data:`VOCAB_BUILDERS`, for vocabularies shipped with the code;
    - a registered dataset vocabulary name, downloaded from
      :data:`VOCAB_REGISTRY`;
    - a ``dict`` in the same JSON layout, for inline experiment configs;
    - a path to such a JSON file.
    """

    if name is None:
        return None
    if isinstance(name, dict):
        return _finalize_vocab(name)
    if isinstance(name, str) and os.path.isfile(name):
        with open(name, encoding="utf-8") as file_obj:
            return _finalize_vocab(json.load(file_obj))
    if name in VOCAB_BUILDERS:
        return VOCAB_BUILDERS[name]()
    return _build_vocab_from_name(name)


@functools.lru_cache(maxsize=None)
def _build_vocab_from_name(name: str) -> dict:
    path = download.get_datasets_path_from_url(
        VOCAB_REGISTRY[name],
        VOCAB_MD5_REGISTRY[name],
    )
    with open(path, encoding="utf-8") as file_obj:
        vocabularies = json.load(file_obj)
    return _finalize_vocab(vocabularies)
