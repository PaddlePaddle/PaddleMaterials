# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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

import os
import os.path as osp
import pickle
from typing import Any
from typing import Callable
from typing import Dict
from typing import Optional

import numpy as np
import paddle
import pandas as pd
from paddle.io import Dataset

from ppmat.datasets.build_mixture import BuildMixture
from ppmat.models import build_graph_converter
from ppmat.utils import download
from ppmat.utils import logger
from ppmat.utils.misc import RankZeroOnly
from ppmat.utils.misc import is_equal


class BinaryMixtureDataset(Dataset):
    """Binary-mixture activity-coefficient dataset.

    Molecular graphs are built once and cached as indexed pickle files.

    Args:
        path: Mixture CSV. Registered datasets download missing files.
        solvent_list_path: CSV mapping solvent IDs to SMILES. Defaults to
            solvent_list.csv in the dataset directory.
        vocab: Vocabulary supplied by the dataloader.
        build_molecule_cfg: Options for BuildMolecule. Defaults to SMILES.
        build_graph_cfg: Config for building molecular graphs.
        property_names: CSV columns to expose as labels, in component order.
        transforms: Optional transform applied to each assembled sample.
        filter_unvalid: Exclude rows with nonfinite selected labels.
        cache_path: Directory for cached molecular graphs. Defaults to a
            ``_cache`` sibling of the data directory.
        overwrite: Whether to rebuild the cache even if it exists.
    """

    name = None
    url = None
    md5 = None

    def __init__(
        self,
        path: Optional[str] = None,
        solvent_list_path: Optional[str] = None,
        vocab: Optional[Dict] = None,
        build_graph_cfg: Optional[Dict] = None,
        build_molecule_cfg: Optional[Dict] = None,
        property_names: Optional[list[str]] = None,
        transforms: Optional[Callable] = None,
        cache_path: Optional[str] = None,
        overwrite: bool = False,
        filter_unvalid: bool = True,
    ):
        super().__init__()

        if self.url and (path is None or not osp.exists(path)):
            logger.message("The dataset is not found. Will download it now.")
            root_path = download.get_datasets_path_from_url(self.url, self.md5)
            filename = osp.basename(path) if path is not None else "all.csv"
            if filename in ("train.csv", "val.csv"):
                filename = osp.join(osp.basename(osp.dirname(path)), filename)
            path = osp.join(root_path, self.name, filename)

        self.path = path
        if isinstance(property_names, str):
            property_names = [property_names]
        self.property_names = property_names if property_names is not None else []

        if solvent_list_path is None:
            directory = osp.dirname(path)
            if osp.basename(directory).startswith("fold_"):
                directory = osp.dirname(directory)
            solvent_list_path = osp.join(directory, "solvent_list.csv")
        self.solvent_list_path = solvent_list_path
        self.vocab = vocab
        self.build_graph_cfg = build_graph_cfg or {
            "__class_name__": "MolecularGraphConverter",
            "__init_params__": {
                "remove_h": False,
                "add_self_loops": True,
                "edge_mode": "bidirectional",
            },
        }
        self.build_molecule_cfg = build_molecule_cfg or {"format": "smiles"}
        self.transforms = transforms

        if cache_path is not None:
            self.cache_path = cache_path
        else:
            self.cache_path = osp.join(
                osp.split(path)[0] + "_cache",
                osp.splitext(osp.basename(path))[0],
            )
        logger.info(f"Cache path: {self.cache_path}")

        self.overwrite = overwrite
        self.filter_unvalid = filter_unvalid
        self.cache_exists = osp.exists(self.cache_path)

        self.row_data = self.read_data(path)
        self.property_data = self.read_property_data(self.row_data, self.property_names)
        if self.filter_unvalid and self.property_names:
            self.filter_unvalid_by_property()
        self.num_samples = len(self.row_data)
        logger.info(f"Load {self.num_samples} samples from {path}")

        self.solvent_smiles = self.read_solvent_smiles(solvent_list_path)
        self.solvent_ids = list(self.solvent_smiles)
        self.num_solvents = len(self.solvent_ids)

        # The cache follows the first occurrence of each solvent in the CSV.
        self.mixture_indices = (
            pd.Index(self.solvent_ids)
            .get_indexer(self.row_data[["solv1", "solv2"]].to_numpy().ravel())
            .reshape(-1, 2)
        )
        self.compositions = self.row_data["solv1_x"].to_numpy()
        graph_cache_path = osp.join(self.cache_path, "graphs")
        self.graphs = [
            osp.join(graph_cache_path, f"{index:010d}.pkl")
            for index in range(self.num_solvents)
        ]
        config_cache_path = osp.join(self.cache_path, "build_graph_cfg.pkl")

        cache_config = {
            "build_graph_cfg": self.build_graph_cfg,
            "vocab": self.vocab,
            "build_molecule_cfg": self.build_molecule_cfg,
            "format": "molecular_graph_and_atom_properties",
            "solvent_ids": self.solvent_ids,
            "solvent_smiles": [
                self.solvent_smiles[solvent_id] for solvent_id in self.solvent_ids
            ],
        }

        # All ranks must synchronize even if the cache appears during startup.
        with RankZeroOnly() as is_master:
            if not is_master:
                return
            if self.cache_exists and not self.overwrite:
                try:
                    cached_config = self.load_from_cache(config_cache_path)
                    if not is_equal(cached_config, cache_config):
                        logger.info("Graph configuration changed. Rebuilding graphs.")
                        self.overwrite = True
                    elif not all(osp.exists(path) for path in self.graphs):
                        logger.info("Graph cache incomplete. Rebuilding graphs.")
                        self.overwrite = True
                    else:
                        logger.info("Reusing cached molecular graphs.")
                except (OSError, EOFError, pickle.UnpicklingError) as error:
                    logger.warning(f"Cannot read graph cache metadata: {error}")
                    self.overwrite = True

            if self.overwrite or not self.cache_exists:
                os.makedirs(graph_cache_path, exist_ok=True)
                builder = BuildMixture(
                    build_graph_converter(self.build_graph_cfg, vocab=self.vocab),
                    self.build_molecule_cfg,
                )
                for graph_path, solvent_id in zip(self.graphs, self.solvent_ids):
                    self.save_to_cache(
                        graph_path,
                        builder.build_solvent(self.solvent_smiles[solvent_id]),
                    )
                self.save_to_cache(config_cache_path, cache_config)
                logger.info(f"Save {self.num_solvents} graphs to {graph_cache_path}")

    def read_data(self, path):
        """Read the binary-mixture records."""
        return pd.read_csv(path, low_memory=False)

    def read_property_data(self, data: pd.DataFrame, property_names: list[str]):
        return {
            name: pd.to_numeric(data[name], errors="coerce").to_numpy(dtype=np.float32)
            for name in property_names
        }

    def filter_unvalid_by_property(self):
        valid = np.isfinite(np.column_stack(list(self.property_data.values()))).all(
            axis=1
        )
        self.row_data = self.row_data.loc[valid].reset_index(drop=True)
        self.property_data = {
            name: values[valid] for name, values in self.property_data.items()
        }

    def read_solvent_smiles(self, solvent_list_path):
        """Read SMILES for solvent IDs used by the dataset."""
        solvents = pd.read_csv(solvent_list_path, index_col="solvent_id")
        if "smiles_can" not in solvents:
            raise ValueError("Solvent metadata must contain 'smiles_can'.")
        solvent_ids = pd.unique(
            self.row_data[["solv1", "solv2"]].to_numpy().ravel()
        ).tolist()
        return {
            solvent_id: solvents.loc[solvent_id, "smiles_can"]
            for solvent_id in solvent_ids
        }

    def save_to_cache(self, cache_path: str, data: Any):
        with open(cache_path, "wb") as file:
            pickle.dump(data, file)

    def load_from_cache(self, cache_path: str):
        if osp.exists(cache_path):
            with open(cache_path, "rb") as file:
                return pickle.load(file)
        raise FileNotFoundError(f"No such file or directory: {cache_path}")

    def __getitem__(self, idx: int):
        """Get one binary-mixture sample."""
        if isinstance(idx, paddle.Tensor):
            idx = idx.item()
        first, second = self.mixture_indices[idx]
        data = BuildMixture.build_mixture(
            self.load_from_cache(self.graphs[first]),
            self.load_from_cache(self.graphs[second]),
            self.compositions[idx],
        )
        data.update(
            {
                name: np.asarray([values[idx]], dtype=np.float32)
                for name, values in self.property_data.items()
            }
        )
        if len(self.property_names) == 2:
            data["gamma"] = np.asarray(
                [self.property_data[name][idx] for name in self.property_names],
                dtype=np.float32,
            )
        data["id"] = self.row_data["id"].iloc[idx] if "id" in self.row_data else idx
        return self.transforms(data) if self.transforms is not None else data

    def __len__(self):
        return self.num_samples


class BinaryActivityDataset(BinaryMixtureDataset):
    """Preprocessed binaryGamma data with five composition folds."""

    name = "binary_activity"
    url = (
        "https://paddle-org.bj.bcebos.com/paddlematerials/datasets/"
        "thermodynamic_data_of_binary_mixtures/binary_activity.zip"
    )
    md5 = "943b11bacf2a2a1058563471491071a7"
