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

"""Turn CIF text into the token stream that CrystaLLM trains on.

A CIF is parsed and written back
with its space group detected (:func:`symmetrize_cif`), augmented with the
atomic properties block and single-precision numbers (:func:`augment_cif`),
stripped of the lines the model never sees (:func:`clean_cif`) and finally
tokenized (:func:`tokenize_cifs`).
"""

from __future__ import annotations

from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter

from ppmat.models.crystallm import cif
from ppmat.models.crystallm.tokenizer import CIFTokenizer
from ppmat.utils import logger

DATA_TOKEN = "data_"


def symmetrize_cif(cif_str: str, symprec: float = 0.1) -> str:
    """Write a CIF back with the space group detected in its structure.

    The structure is parsed, so a CIF that lists every atom of a P1 cell comes
    back with its symmetry operations and one site per orbit. The text that
    :class:`pymatgen.io.cif.CifWriter` produces depends on the pymatgen
    version.

    Args:
        cif_str: The CIF text.
        symprec: The symmetry tolerance in angstrom passed to
            :class:`SpacegroupAnalyzer`.

    Returns:
        The symmetrized CIF text.
    """
    structure = Structure.from_str(cif_str, fmt="cif")
    return str(CifWriter(structure, symprec=symprec))


def augment_cif(cif_str: str, oxi: bool = False, decimal_places: int = 4) -> str:
    """Augment a CIF.

    The ``data_`` block name becomes the non-reduced formula, only the
    identity symmetry operation is kept, the atom-type properties block
    (electronegativity, radius and ionic radius) is
    inserted and every number is rounded to ``decimal_places``.

    Args:
        cif_str: The CIF text, with a ``_cell_formula_units_Z`` and a
            ``_chemical_formula_sum`` tag.
        oxi: Whether the elements carry oxidation states.
        decimal_places: The number of decimal places to round to.

    Returns:
        The augmented CIF text.

    Raises:
        ValueError: If the formula units are zero, which marks an erroneous
            CIF, or the CIF lacks a tag the augmentation needs.
    """
    if cif.extract_formula_units(cif_str) == 0:
        raise ValueError("the CIF has formula units Z = 0")
    cif_str = cif.replace_data_formula_with_nonreduced_formula(cif_str)
    cif_str = cif.semisymmetrize_cif(cif_str)
    cif_str = cif.add_atomic_props_block(cif_str, oxi=oxi)
    return cif.round_numbers(cif_str, decimal_places=decimal_places)


def clean_cif(cif_str: str) -> str:
    """Drop the lines the model never sees from a CIF.

    Blank lines, comment lines and lines that mention pymatgen are removed,
    the remaining lines are stripped, and the text ends with an empty line so
    that consecutive CIFs are separated by two newlines.

    Args:
        cif_str: The CIF text.

    Returns:
        The cleaned CIF text.
    """
    lines = []
    for line in cif_str.split("\n"):
        line = line.strip()
        if len(line) > 0 and not line.startswith("#") and "pymatgen" not in line:
            lines.append(line)
    lines.append("\n")
    return "\n".join(lines)


def preprocess_cifs(
    cifs: Sequence[str], oxi: bool = False, decimal_places: int = 4
) -> List[Optional[str]]:
    """Symmetrize, augment and clean CIFs, dropping the ones that fail.

    A CIF is dropped when its formula units are zero, the mark of an
    erroneous CIF (checked on the input, as writing the structure back would
    set them to one), or when its structure
    cannot be parsed or written or a tag the augmentation needs is missing.

    Args:
        cifs: The CIF texts.
        oxi: Whether the elements carry oxidation states.
        decimal_places: The number of decimal places to round to.

    Returns:
        The cleaned CIF texts, ``None`` at the position of every dropped CIF.
    """
    results: List[Optional[str]] = []
    for index, cif_str in enumerate(cifs):
        try:
            if cif.extract_formula_units(cif_str) == 0:
                raise ValueError("the CIF has formula units Z = 0")
            results.append(
                clean_cif(augment_cif(symmetrize_cif(cif_str), oxi, decimal_places))
            )
        # pymatgen raises many exception types on malformed input; every
        # CIF that raises is dropped, whatever the error.
        except Exception as e:
            logger.info(f"CIF at index {index} is dropped: {e}")
            results.append(None)
    num_dropped = results.count(None)
    logger.info(
        f"{len(results) - num_dropped} of {len(results)} CIFs preprocessed, "
        f"{num_dropped} dropped"
    )
    return results


def tokenize_cifs(
    cifs: Sequence[Optional[str]], tokenizer: CIFTokenizer
) -> Tuple[np.ndarray, np.ndarray]:
    """Tokenize cleaned CIFs and concatenate them into one token stream.

    The CIFs are joined in the order given, without a separator. Every CIF
    must open on the ``data_`` token.

    Args:
        cifs: The cleaned CIF texts, as returned by :func:`preprocess_cifs`;
            ``None`` entries are skipped.
        tokenizer: The tokenizer, built on the vocabulary the stream uses.

    Returns:
        A tuple of the uint16 token stream and the int64 positions at which
        the CIFs start.

    Raises:
        ValueError: If a CIF does not start with the ``data_`` token or the
            vocabulary has no such token.
    """
    data_token_id = tokenizer.token_to_id.get(DATA_TOKEN)
    if data_token_id is None:
        raise ValueError(f"the vocabulary has no {DATA_TOKEN!r} token")

    tokens: List[int] = []
    starts: List[int] = []
    for cif_str in cifs:
        if cif_str is None:
            continue
        ids = tokenizer.encode(tokenizer.tokenize_cif(cif_str))
        if not ids or ids[0] != data_token_id:
            raise ValueError(f"the CIF does not start with {DATA_TOKEN!r}:\n{cif_str}")
        starts.append(len(tokens))
        tokens.extend(ids)

    return np.array(tokens, dtype=np.uint16), np.array(starts, dtype=np.int64)
