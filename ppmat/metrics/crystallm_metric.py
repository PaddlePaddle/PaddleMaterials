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

"""Combined evaluation metric of CrystaLLM."""

from collections import Counter
from collections import OrderedDict
from typing import Any
from typing import Dict
from typing import List

import numpy as np
import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Element
from pymatgen.core import Structure

from ppmat.datasets.cif_prompt_dataset import resolve_data_path
from ppmat.metrics.utils import smact_validity
from ppmat.metrics.utils import structure_validity
from ppmat.models.crystallm.cif import extract_space_group_symbol
from ppmat.models.crystallm.cif import is_sensible
from ppmat.models.crystallm.cif import is_valid
from ppmat.models.crystallm.cif import replace_symmetry_operators
from ppmat.utils import logger


def is_valid_structure(structure: Structure) -> bool:
    """Check the composition and the structure of a crystal structure.

    Args:
        structure (Structure): The structure.

    Returns:
        bool: Whether the composition is charge balanced and the structure
        has no pair of sites closer than 0.5 A and a volume of at least
        0.1 A^3.
    """
    counter = Counter(str(specie) for specie in structure.species)
    symbols = sorted(counter)
    counts = np.array([counter[symbol] for symbol in symbols])
    # smact's Pauling test depends on the order of the elements: the element
    # symbols are sorted alphabetically.
    comp_valid = smact_validity(
        [Element(symbol).Z for symbol in symbols],
        tuple((counts / np.gcd.reduce(counts)).astype(int).tolist()),
    )
    return comp_valid and structure_validity(structure)


class CrystaLLMMetric:
    """Validity rate and CSP match rate of generated CIF text.

    The metric is given the results of the sampler, a list of items with the
    keys ``id`` and ``cif``. The text is evaluated as it is; post-processing
    is the job of the sampler's ``post_transforms``.

    For ``valid_rate``, a file stating a space group other than ``P 1`` gets
    the full operations of that group first; it is valid when ``is_valid``
    holds, i.e. the cell is
    sensible, the formulas agree, the atom site multiplicities agree, the
    bond length score is at least 1 and the stated space group is the one
    detected in the structure. A file that raises on any of these counts as
    invalid.

    For ``match_rate`` and ``rms_dist``, the generations are grouped by
    ``id``, each
    generation must be sensible and pass the composition and structure
    validity checks before it is compared with the ground truth of that id
    taken from the ``cif`` column of the CSV; an id matches when at least one
    of its generations matches, and its RMSD is the smallest among the
    matching ones. ``match_rate`` is the fraction of matching ids and
    ``rms_dist`` the mean RMSD of the matching ids.

    Args:
        gt_file_path (str): Path of the CSV file with the ground truth; it
            needs the columns ``material_id`` and ``cif``. A path that does
            not exist is taken from the registered data package.
        stol (float): Site tolerance of the structure matcher.
        angle_tol (float): Angle tolerance of the structure matcher, in
            degrees.
        ltol (float): Lattice tolerance of the structure matcher.
    """

    def __init__(
        self,
        gt_file_path: str,
        stol: float = 0.5,
        angle_tol: float = 10,
        ltol: float = 0.3,
    ):
        if not gt_file_path.endswith(".csv"):
            raise ValueError("gt_file_path should be a CSV file")
        for name, value in [("stol", stol), ("angle_tol", angle_tol), ("ltol", ltol)]:
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"{name} should be a positive number")
        gt_file_path = resolve_data_path(gt_file_path)
        self.gt_file_path = gt_file_path
        self.matcher = StructureMatcher(stol=stol, angle_tol=angle_tol, ltol=ltol)
        table = pd.read_csv(gt_file_path)
        missing = {"material_id", "cif"} - set(table.columns)
        if missing:
            raise ValueError(f"{gt_file_path} is missing the columns {sorted(missing)}")
        self.gt_cifs = {
            str(material_id): cif
            for material_id, cif in zip(table["material_id"], table["cif"])
        }

    def _is_valid_cif(self, cif: str) -> bool:
        try:
            space_group_symbol = extract_space_group_symbol(cif)
            if space_group_symbol is not None and space_group_symbol != "P 1":
                cif = replace_symmetry_operators(cif, space_group_symbol)
            return bool(is_valid(cif))
        except Exception:
            return False

    def get_valid_rate(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        valid_flags = [self._is_valid_cif(item["cif"]) for item in results]
        n_valid = sum(valid_flags)
        return {
            "valid_rate": n_valid / len(results),
            "n_valid": n_valid,
            "n_total": len(results),
        }

    def get_match_rate_and_rms(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        gen_cifs: "OrderedDict[str, List[str]]" = OrderedDict()
        for item in results:
            gen_cifs.setdefault(str(item["id"]), []).append(item["cif"])

        rms_dists = []
        for material_id, cifs in gen_cifs.items():
            gt_structure = Structure.from_str(self.gt_cifs[material_id], fmt="cif")
            id_rms_dists = []
            for cif in cifs:
                try:
                    if not is_sensible(cif):
                        continue
                    structure = Structure.from_str(cif, fmt="cif")
                    if not is_valid_structure(structure):
                        continue
                    rms_dist = self.matcher.get_rms_dist(structure, gt_structure)
                    if rms_dist is not None:
                        id_rms_dists.append(rms_dist[0])
                except Exception:
                    continue
            rms_dists.append(min(id_rms_dists) if id_rms_dists else None)

        matched = [rms for rms in rms_dists if rms is not None]
        return {
            "match_rate": len(matched) / len(rms_dists),
            "n_matched": len(matched),
            "rms_dist": float(np.mean(matched)) if matched else None,
        }

    def __call__(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute the metrics of a list of sampled results.

        Args:
            results (List[Dict[str, Any]]): The items returned by the
                sampler; each needs the keys ``id`` and ``cif``.

        Returns:
            Dict[str, Any]: ``valid_rate``, ``n_valid`` and ``n_total`` over
            the generations; ``match_rate``, ``n_matched`` and ``rms_dist``
            over the ids.
        """
        if not isinstance(results, (list, tuple)) or len(results) == 0:
            raise ValueError("results should be a non-empty list of sampled items")
        unknown_ids = set()
        for item in results:
            if not {"id", "cif"} <= set(item):
                raise ValueError("each result should have the keys `id` and `cif`")
            if str(item["id"]) not in self.gt_cifs:
                unknown_ids.add(str(item["id"]))
        if unknown_ids:
            raise ValueError(
                f"could not find IDs {sorted(unknown_ids)} in ground truth"
            )
        metrics = self.get_valid_rate(results)
        logger.info(f"valid: {metrics['n_valid']}/{metrics['n_total']}")
        metrics.update(self.get_match_rate_and_rms(results))
        return metrics
