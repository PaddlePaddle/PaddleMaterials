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

from __future__ import annotations

import os.path as osp
from typing import Any
from typing import Dict
from typing import List
from typing import Optional

import pandas as pd
from paddle.io import Dataset

from ppmat.utils import download
from ppmat.utils import logger
from ppmat.utils.cif import check_material_ids

DATA_LINE_PREFIX = "data_"
SPACE_GROUP_TAG = "_symmetry_space_group_name_H-M"


def resolve_data_path(path: str) -> str:
    """The local path of a file of the Perov-5 data package.

    A path that does not exist is taken from the package registered in the
    suite, downloaded into the suite's cache when it is not there yet.
    """
    if not osp.exists(path):
        logger.message("The dataset is not found. Will download it now.")
        root_path = download.get_datasets_path_from_url(
            CIFPromptDataset.url, CIFPromptDataset.md5
        )
        path = osp.join(root_path, CIFPromptDataset.name, osp.basename(path))
    return path


class CIFPromptDataset(Dataset):
    r"""Prompts for unconditional or space group conditioned CIF generation.

    Each sample holds the id of a material and the head of its CIF text: the
    ``data_`` line, optionally followed by the lines up to the space group one.
    The ``data_`` line must carry the unreduced formula the model is trained
    on (``data_K1Sb1N1O2``); the released ``test.csv`` holds the preprocessed
    test set, whose first lines are the released prompts. With ``num_samples``
    the CSV is not read and every sample is the unconditional prompt ``data_``.
    The ``material_id`` column must hold every id once, and an id must not
    contain ``/`` or ``\``: the sampler names its files after the id.

    Args:
        path (str, optional): The path of the CSV file with the ``material_id``
            and ``cif`` columns, if path is not exists, it will be downloaded.
            Defaults to "./data/perov_5_tokens/test.csv".
        with_spacegroup (bool, optional): Whether to extend each prompt up to
            the line holding ``_symmetry_space_group_name_H-M``. Defaults to
            False.
        num_samples (Optional[int], optional): Number of unconditional prompts.
            If None, prompts come from the CSV. Defaults to None.
        vocab (Optional[Dict[str, Dict[str, Any]]], optional): The vocabulary
            package built by ``build_vocab``, injectable by the training entry.
            It is not used by this dataset. Defaults to None.
        **kwargs (Any): for compatibility.
    """

    name = "perov_5_tokens"
    url = (
        "https://paddle-org.bj.bcebos.com/paddlematerials/datasets/"
        "perov_5_tokens/perov_5_tokens.zip"
    )
    md5 = "a094724fe16ea1d5bb7b8a0a7cd2fe95"

    def __init__(
        self,
        path: str = "./data/perov_5_tokens/test.csv",
        with_spacegroup: bool = False,
        num_samples: Optional[int] = None,
        vocab: Optional[Dict[str, Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()

        if num_samples is not None:
            if num_samples < 1:
                raise ValueError(f"num_samples must be positive, but got {num_samples}")
            if with_spacegroup:
                raise ValueError(
                    "with_spacegroup requires a CSV and cannot be combined "
                    "with num_samples"
                )
        self.with_spacegroup = with_spacegroup
        self.num_samples = num_samples

        if num_samples is not None:
            self.path = path
            self.ids: List[Any] = []
            self.prompts: List[str] = []
            return

        path = resolve_data_path(path)
        self.path = path

        table = pd.read_csv(path)
        missing = {"material_id", "cif"} - set(table.columns)
        if missing:
            raise ValueError(f"{path} is missing the columns {sorted(missing)}")
        self.ids = check_material_ids(table["material_id"], path)
        # Samples keep the CSV values so numeric ids stay numeric in batches.
        self._sample_ids = table["material_id"].tolist()
        self.prompts = [
            self._extract_prompt(cif, material_id)
            for cif, material_id in zip(table["cif"], self._sample_ids)
        ]
        logger.info(f"Load {len(self.prompts)} prompts from {path}")

    def _extract_prompt(self, cif: str, material_id: Any) -> str:
        """Take the ``data_`` line, optionally up to the space group line."""

        lines = [line.strip(" \t") for line in str(cif).split("\n")]
        begin = next(
            (i for i, line in enumerate(lines) if line.startswith(DATA_LINE_PREFIX)),
            None,
        )
        if begin is None:
            raise ValueError(f"The CIF of {material_id} has no data_ line")
        end = begin + 1
        if self.with_spacegroup:
            offset = next(
                (
                    i
                    for i, line in enumerate(lines[begin:], start=begin)
                    if line.startswith(SPACE_GROUP_TAG)
                ),
                None,
            )
            if offset is None:
                raise ValueError(f"The CIF of {material_id} has no space group line")
            end = offset + 1
        return "\n".join(lines[begin:end]) + "\n"

    def __len__(self) -> int:
        if self.num_samples is not None:
            return self.num_samples
        return len(self.prompts)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get item at index idx.

        Args:
            idx (int): The index of the sample.

        Returns:
            Dict[str, Any]: The ``id`` and the ``prompt`` text.
        """
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} is out of range for {len(self)} samples")
        if self.num_samples is not None:
            return {"id": f"uncond_{idx}", "prompt": DATA_LINE_PREFIX}
        return {"id": self._sample_ids[idx], "prompt": self.prompts[idx]}
