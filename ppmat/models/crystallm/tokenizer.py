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

# Adapted from https://github.com/lantunes/CrystaLLM

"""Tokenizer for CIF text in the CrystaLLM vocabulary."""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict
from typing import Iterable
from typing import List
from typing import Sequence
from typing import Union

UNK_TOKEN = "<unk>"
SG_SUFFIX = "_sg"

ATOMS = [
    "Si",
    "C",
    "Pb",
    "I",
    "Br",
    "Cl",
    "Eu",
    "O",
    "Fe",
    "Sb",
    "In",
    "S",
    "N",
    "U",
    "Mn",
    "Lu",
    "Se",
    "Tl",
    "Hf",
    "Ir",
    "Ca",
    "Ta",
    "Cr",
    "K",
    "Pm",
    "Mg",
    "Zn",
    "Cu",
    "Sn",
    "Ti",
    "B",
    "W",
    "P",
    "H",
    "Pd",
    "As",
    "Co",
    "Np",
    "Tc",
    "Hg",
    "Pu",
    "Al",
    "Tm",
    "Tb",
    "Ho",
    "Nb",
    "Ge",
    "Zr",
    "Cd",
    "V",
    "Sr",
    "Ni",
    "Rh",
    "Th",
    "Na",
    "Ru",
    "La",
    "Re",
    "Y",
    "Er",
    "Ce",
    "Pt",
    "Ga",
    "Li",
    "Cs",
    "F",
    "Ba",
    "Te",
    "Mo",
    "Gd",
    "Pr",
    "Bi",
    "Sc",
    "Ag",
    "Rb",
    "Dy",
    "Yb",
    "Nd",
    "Au",
    "Os",
    "Pa",
    "Sm",
    "Be",
    "Ac",
    "Xe",
    "Kr",
    "He",
    "Ne",
    "Ar",
]

DIGITS = [str(d) for d in range(10)]

KEYWORDS = [
    "_cell_length_b",
    "_atom_site_occupancy",
    "_atom_site_attached_hydrogens",
    "_cell_length_a",
    "_cell_angle_beta",
    "_symmetry_equiv_pos_as_xyz",
    "_cell_angle_gamma",
    "_atom_site_fract_x",
    "_symmetry_space_group_name_H-M",
    "_symmetry_Int_Tables_number",
    "_chemical_formula_structural",
    "_chemical_name_systematic",
    "_atom_site_fract_y",
    "_atom_site_symmetry_multiplicity",
    "_chemical_formula_sum",
    "_atom_site_label",
    "_atom_site_type_symbol",
    "_cell_length_c",
    "_atom_site_B_iso_or_equiv",
    "_symmetry_equiv_pos_site_id",
    "_cell_volume",
    "_atom_site_fract_z",
    "_cell_angle_alpha",
    "_cell_formula_units_Z",
    "loop_",
    "data_",
]

EXTENDED_KEYWORDS = [
    "_atom_type_symbol",
    "_atom_type_electronegativity",  # does not exist in CIF spec
    "_atom_type_radius",  # does not exist in CIF spec
    "_atom_type_ionic_radius",  # does not exist in CIF spec
    "_atom_type_oxidation_number",
]

SYMBOLS = ["x", "y", "z", ".", "(", ")", "+", "-", "/", "'", ",", " ", "\n"]

SPACE_GROUP_TAG = "_symmetry_space_group_name_H-M"


class CIFTokenizer:
    """Tokenize CIF text with the CrystaLLM vocabulary.

    The vocabulary is the ``token`` entry built by
    :func:`ppmat.vocab.build_vocab` (a dict holding a ``tokens`` list), or the
    list of decoded token strings itself. A space-group token is a vocabulary
    entry other than an atom, a digit, a keyword, a symbol and the unknown
    token; when a symbol is both an atom and a space group (``Pm``), the first
    occurrence is the atom and the next one the space group. On the encoding
    side a space-group symbol carries the ``_sg`` suffix so that it stays
    distinct from look-alike atoms and digits (``Pm`` the space group versus
    ``Pm`` the atom, ``P1`` versus ``P`` and ``1``); the suffix is dropped on
    the decoding side. Tokens that the vocabulary does not know fall back to
    ``<unk>``.

    Args:
        vocab: The vocabulary package (a dict with a ``token`` role) or a list
            of token strings holding the ``<unk>`` token.

    Raises:
        TypeError: If ``vocab`` is neither a vocabulary package nor a list of
            tokens.
        ValueError: If the vocabulary lacks the unknown token or space-group
            symbols.
    """

    def __init__(self, vocab: Union[Dict, Sequence[str]]):
        if isinstance(vocab, dict):
            if "token" not in vocab:
                raise TypeError("vocab must contain a 'token' entry")
            tokens = list(vocab["token"]["tokens"])
        elif isinstance(vocab, Sequence) and not isinstance(vocab, str):
            tokens = list(vocab)
        else:
            raise TypeError(
                f"vocab must be a dict or a sequence of tokens, got {type(vocab)}"
            )
        if UNK_TOKEN not in tokens:
            raise ValueError(f"vocab must contain the {UNK_TOKEN} token")

        non_space_groups = Counter(
            ATOMS + DIGITS + KEYWORDS + EXTENDED_KEYWORDS + SYMBOLS
        )
        non_space_groups[UNK_TOKEN] = 1

        # id -> token on the decoding side
        self._tokens = tokens
        # token -> id; space groups are only reachable with the '_sg' suffix
        self._token_to_id = {}
        self._encode_to_id = {}
        self.space_groups = []
        plain_tokens = []
        for index, token in enumerate(tokens):
            self._token_to_id.setdefault(token, index)
            if non_space_groups[token] > 0:
                non_space_groups[token] -= 1
                plain_tokens.append(token)
                self._encode_to_id.setdefault(token, index)
            else:
                self.space_groups.append(token)
                self._encode_to_id[token + SG_SUFFIX] = index
        if not self.space_groups:
            raise ValueError("vocab does not contain any space group symbol")

        # The longest tokens are tried first so that e.g. 'Pmn2_1' is not split.
        encoded_tokens = plain_tokens + [sg + SG_SUFFIX for sg in self.space_groups]
        self._escaped_tokens = sorted(
            (re.escape(t) for t in encoded_tokens), key=len, reverse=True
        )
        self._unk_id = self._token_to_id[UNK_TOKEN]

    @property
    def vocab_size(self) -> int:
        """Number of token ids in the vocabulary."""
        return len(self._tokens)

    @property
    def token_to_id(self) -> Dict[str, int]:
        """Mapping from decoded token string to id."""
        return dict(self._token_to_id)

    @property
    def id_to_token(self) -> Dict[int, str]:
        """Mapping from id to decoded token string."""
        return dict(enumerate(self._tokens))

    def encode(self, tokens: Iterable[str]) -> List[int]:
        """Encode a sequence of tokens into a list of ids.

        Space-group tokens carry the ``_sg`` suffix, as produced by
        :meth:`tokenize_cif`. Tokens that are not in the vocabulary, the
        unknown token included, are mapped to ``<unk>``.

        Args:
            tokens: Tokens to encode.

        Returns:
            The token ids.
        """
        return [self._encode_to_id.get(token, self._unk_id) for token in tokens]

    def decode(self, ids: Iterable[int]) -> str:
        """Decode a sequence of ids into a string.

        Args:
            ids: Token ids.

        Returns:
            The decoded text.
        """
        return "".join(self._tokens[int(i)] for i in ids)

    def tokenize_cif(self, cif_string: str, single_spaces: bool = True) -> List[str]:
        """Split CIF text into vocabulary tokens.

        The value of ``_symmetry_space_group_name_H-M`` is tagged with the
        ``_sg`` suffix. Anything the vocabulary does not know is replaced by
        ``<unk>``.

        Args:
            cif_string: The CIF text.
            single_spaces: Whether to collapse runs of spaces and tabs into a
                single space.

        Returns:
            The tokens.
        """
        space_groups = "|".join(re.escape(sg) for sg in self.space_groups)
        cif_string = re.sub(
            rf"({SPACE_GROUP_TAG} *\b({space_groups}))\n",
            rf"\1{SG_SUFFIX}\n",
            cif_string,
        )

        # Add a regex pattern to match any sequence of characters separated by
        # whitespace or punctuation
        token_pattern = "|".join(self._escaped_tokens)
        full_pattern = f"({token_pattern}|\\w+|[\\.,;!?])"

        if single_spaces:
            cif_string = re.sub(r"[ \t]+", " ", cif_string)
        tokens = re.findall(full_pattern, cif_string)

        # Replace unrecognized tokens with the unknown token
        return [token if token in self._encode_to_id else UNK_TOKEN for token in tokens]
