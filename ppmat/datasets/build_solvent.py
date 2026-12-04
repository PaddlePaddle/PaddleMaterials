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

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from ppmat.datasets.build_molecule import BuildMolecule


class BuildSolvent:
    """Build molecular graphs and hydrogen-bond descriptors for solvents.

    Args:
        graph_converter: Converter built by ``build_graph_converter``.
        build_molecule_cfg: Options for ``BuildMolecule``. Defaults to SMILES.
    """

    def __init__(self, graph_converter, build_molecule_cfg=None):
        self.graph_converter = graph_converter
        self.build_molecule = BuildMolecule(
            **(build_molecule_cfg or {"format": "smiles"})
        )

    def __call__(self, molecule_data):
        molecule = self.build_molecule(molecule_data)
        if molecule is None:
            raise ValueError(f"Invalid molecule: {molecule_data}")
        graph = self.graph_converter(molecule)
        if graph is None:
            raise ValueError(f"Failed to build molecular graph: {molecule_data}")
        atoms = Chem.RemoveHs(molecule) if self.graph_converter.remove_h else molecule
        atom_properties = np.asarray(
            [
                (
                    atom.GetDegree(),
                    atom.GetImplicitValence(),
                    atom.GetFormalCharge(),
                    atom.GetNumRadicalElectrons(),
                    int(atom.GetHybridization()),
                    int(atom.GetIsAromatic()),
                    atom.GetTotalNumHs(),
                )
                for atom in atoms.GetAtoms()
            ],
            dtype=np.int64,
        )
        hba = rdMolDescriptors.CalcNumHBA(molecule)
        hbd = rdMolDescriptors.CalcNumHBD(molecule)
        return {
            "graph": graph,
            "atom_properties": atom_properties,
            "hba": hba,
            "hbd": hbd,
        }
