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

import os
import os.path as osp
from typing import Any
from typing import Dict
from typing import Optional

import numpy as np
import pandas as pd
from paddle.io import Dataset

from ppmat.utils import download
from ppmat.utils import logger
from ppmat.vocab import build_vocab


class CIFTokenDataset(Dataset):
    """Windows sampled from a read-only memory map of a uint16 CIF token stream.

    Each sample holds ``block_size`` consecutive tokens as ``input_ids`` and the
    same window shifted left by one token as ``labels``. Windows either start at
    the first token of a CIF (``start_mode="cif"``) or at any position
    (``start_mode="uniform"``). In "cif" mode every read draws one CIF start
    afresh at random, so the same index gives different windows over reads.

    Args:
        path (str, optional): The path of the token stream file, if path is not
            exists, it will be downloaded; or the path of a CSV file with the
            ``material_id`` and ``cif`` columns, which is converted on first
            use. Defaults to "./data/perov_5_tokens/train.bin".
        block_size (int, optional): Number of tokens in each window. Defaults to
            1024.
        length (Optional[int], optional): Number of windows in one epoch. If
            None, it equals the number of admissible starts. Defaults to None.
        start_mode (str, optional): "cif" draws, on every read, one CIF start
            uniformly with replacement from the admissible starts; "uniform"
            draws the start of every window uniformly from all admissible
            positions. Defaults to "cif".
        vocab (Optional[Dict[str, Dict[str, Any]]], optional): The vocabulary
            package built by ``build_vocab``, injectable by the training entry.
            The id of the "data_" token is read from it, and a CSV ``path`` is
            tokenized with it. If None, the published vocabulary is used.
            Defaults to None.
        cache_path (Optional[str], optional): Directory that holds files derived
            from this token stream. If None, it is the directory of ``path``
            joined with ``<file name>_cache``. For a CSV ``path`` the converted
            token stream ``tokens.bin`` and the CIF starts ``starts.npy`` are
            written there on first use. Defaults to None.
        oxi (bool, optional): Whether the CIFs of a CSV ``path`` carry oxidation
            states. Ignored for a token stream file. Defaults to False.
    """

    name = "perov_5_tokens"
    url = (
        "https://paddle-org.bj.bcebos.com/paddlematerials/datasets/"
        "perov_5_tokens/perov_5_tokens.zip"
    )
    md5 = "a094724fe16ea1d5bb7b8a0a7cd2fe95"

    data_token = "data_"
    default_data_token_id = 124

    def __init__(
        self,
        path: str = "./data/perov_5_tokens/train.bin",
        block_size: int = 1024,
        length: Optional[int] = None,
        start_mode: str = "cif",
        vocab: Optional[Dict[str, Dict[str, Any]]] = None,
        cache_path: Optional[str] = None,
        oxi: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()

        if start_mode not in ("cif", "uniform"):
            raise ValueError(
                f"start_mode must be 'cif' or 'uniform', but got {start_mode!r}"
            )
        if block_size < 1:
            raise ValueError(f"block_size must be positive, but got {block_size}")
        if length is not None and length < 1:
            raise ValueError(f"length must be positive, but got {length}")

        is_csv = osp.splitext(path)[1].lower() == ".csv"
        if not is_csv and not osp.exists(path):
            logger.message("The dataset is not found. Will download it now.")
            root_path = download.get_datasets_path_from_url(self.url, self.md5)
            path = osp.join(root_path, self.name, osp.basename(path))

        self.block_size = int(block_size)
        self.length = length
        self.start_mode = start_mode

        if cache_path is not None:
            self.cache_path = str(cache_path)
        else:
            # path = ./data/perov_5_tokens/train.bin
            # cache_path = ./data/perov_5_tokens/train_cache
            self.cache_path = osp.join(
                osp.split(path)[0],
                osp.splitext(osp.basename(path))[0] + "_cache",
            )

        if is_csv:
            path = self._convert_csv(path, self.cache_path, vocab, oxi)

        # The token stream that is read: the given file or the converted CSV.
        self.path = path

        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        num_tokens = len(self.data)
        # The last label of a window starting at ``max_start`` is the last token.
        self.max_start = num_tokens - self.block_size - 1
        if self.max_start < 0:
            raise ValueError(
                f"The token stream {path} has {num_tokens} tokens, fewer than "
                f"block_size + 1 = {self.block_size + 1}"
            )

        data_token_id = self.default_data_token_id
        if vocab is not None:
            data_token_id = self._find_data_token_id(vocab)
        self.data_token_id = data_token_id

        if self.start_mode == "cif":
            starts_file = osp.join(self.cache_path, "starts.npy")
            if osp.isfile(starts_file):
                starts = np.load(starts_file)
            else:
                starts = np.flatnonzero(np.asarray(self.data) == data_token_id)
            self.starts = starts[starts <= self.max_start]
            if len(self.starts) == 0:
                raise ValueError(
                    f"No CIF start in {path} is followed by block_size + 1 " f"tokens"
                )

        logger.info(
            f"Load {num_tokens} tokens from {path}, cache path: {self.cache_path}"
        )

    @staticmethod
    def _convert_csv(
        csv_path: str,
        cache_path: str,
        vocab: Optional[Dict[str, Dict[str, Any]]],
        oxi: bool,
    ) -> str:
        """Convert a CSV of CIFs into the cached token stream.

        The CIFs are preprocessed and tokenized on the first call; later calls
        find the token stream in ``cache_path`` and return it as is.

        Args:
            csv_path: The CSV file with the ``material_id`` and ``cif`` columns.
            cache_path: The directory that receives ``tokens.bin`` (the uint16
                token stream) and ``starts.npy`` (the int64 CIF starts).
            vocab: The vocabulary package, or None for the published one.
            oxi: Whether the CIFs carry oxidation states.

        Returns:
            The path of the cached token stream.

        Raises:
            ValueError: If a column is missing or no CIF survives the
                preprocessing.
        """
        tokens_file = osp.join(cache_path, "tokens.bin")
        starts_file = osp.join(cache_path, "starts.npy")
        if osp.isfile(tokens_file):
            return tokens_file

        # Imported here because the models package is heavy to import.
        from ppmat.models.crystallm.preprocess import preprocess_cifs
        from ppmat.models.crystallm.preprocess import tokenize_cifs
        from ppmat.models.crystallm.tokenizer import CIFTokenizer

        frame = pd.read_csv(csv_path)
        for column in ("material_id", "cif"):
            if column not in frame.columns:
                raise ValueError(
                    f"{csv_path} must have a {column!r} column, "
                    f"but has {list(frame.columns)}"
                )
        if vocab is None:
            vocab = build_vocab("crystallm_cif")

        cifs = preprocess_cifs(frame["cif"].tolist(), oxi=oxi)
        tokens, starts = tokenize_cifs(cifs, CIFTokenizer(vocab))
        if len(starts) == 0:
            raise ValueError(f"no CIF in {csv_path} could be preprocessed")

        os.makedirs(cache_path, exist_ok=True)
        # The starts go first: a reader takes the cache as complete once the
        # token stream is in place.
        with open(starts_file + ".tmp", "wb") as file_obj:
            np.save(file_obj, starts)
        tokens.tofile(tokens_file + ".tmp")
        os.replace(starts_file + ".tmp", starts_file)
        os.replace(tokens_file + ".tmp", tokens_file)
        logger.message(
            f"Converted {len(starts)} of {len(cifs)} CIFs of {csv_path} into "
            f"{len(tokens)} tokens, cache path: {cache_path}"
        )
        return tokens_file

    @classmethod
    def _find_data_token_id(cls, vocab: Dict[str, Dict[str, Any]]) -> int:
        for role in vocab.values():
            token_to_id = role.get("token_to_id", {})
            if cls.data_token in token_to_id:
                return int(token_to_id[cls.data_token])
        raise ValueError(
            f"The vocabulary has no {cls.data_token!r} token in any of its roles"
        )

    def __len__(self) -> int:
        if self.length is not None:
            return self.length
        if self.start_mode == "cif":
            return len(self.starts)
        return self.max_start + 1

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get item at index idx.

        Args:
            idx (int): The index of the sample.

        Returns:
            Dict[str, Any]: ``input_ids`` and ``labels`` as int64 arrays of
                shape ``[block_size]``, and the sample ``id``.
        """
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} is out of range for {len(self)} samples")

        if self.start_mode == "cif":
            start = int(self.starts[np.random.randint(0, len(self.starts))])
        else:
            start = int(np.random.randint(0, self.max_start + 1))

        end = start + self.block_size
        return {
            "input_ids": np.asarray(self.data[start:end], dtype=np.int64),
            "labels": np.asarray(self.data[start + 1 : end + 1], dtype=np.int64),
            "id": idx,
        }
