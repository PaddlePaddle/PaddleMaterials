# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Build a topology-only sampling record for a new linear homopolymer."""

import argparse

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import Lipinski


def make_record(psmi, num_units, psmi_rep, seed=42):
    if num_units < 1:
        raise ValueError("num_units must be positive")
    marked = Chem.MolFromSmiles(psmi)
    if marked is None:
        raise ValueError(f"Invalid P-SMILES: {psmi}")
    if len(Chem.GetMolFrags(marked)) != 1:
        raise ValueError("Expected one connected linear repeat unit")
    stars = [a for a in marked.GetAtoms() if a.GetAtomicNum() == 0]
    if len(stars) != 2 or any(a.GetDegree() != 1 for a in stars):
        raise ValueError("Expected exactly two terminal polymerization sites")
    head, tail = [a.GetIdx() for a in stars]
    left, right = [a.GetNeighbors()[0].GetIdx() for a in stars]
    if left == right:
        raise ValueError("The two frame anchors must be distinct atoms")
    link = marked.GetBondBetweenAtoms(left, head).GetBondType()
    if marked.GetBondBetweenAtoms(right, tail).GetBondType() != link:
        raise ValueError("Both polymerization sites must have the same bond type")

    unit = Chem.RWMol(marked)
    unit.ReplaceAtom(head, Chem.Atom(marked.GetAtomWithIdx(right).GetAtomicNum()))
    unit.ReplaceAtom(tail, Chem.Atom(marked.GetAtomWithIdx(left).GetAtomicNum()))
    unit = unit.GetMol()
    Chem.SanitizeMol(unit)
    embedded = Chem.AddHs(unit)
    if AllChem.EmbedMolecule(embedded, randomSeed=seed) < 0:
        raise ValueError("RDKit could not embed the repeat-unit seed geometry")
    template = Chem.RemoveHs(embedded).GetConformer().GetPositions().astype("float32")
    torsions, masks = [], []
    for start, end in unit.GetSubstructMatches(Lipinski.RotatableBondSmarts):
        cut = Chem.RWMol(unit)
        cut.RemoveBond(start, end)
        parts = Chem.GetMolFrags(cut)
        side = next(p for p in parts if end in p)
        mask = np.zeros(len(template), dtype=bool)
        mask[list(side)] = True
        masks.append(mask)
        torsions.append([start, end])

    # Assemble a sparse chain with the same atom order as the sampled coordinates.
    chain = Chem.RWMol()
    previous = None
    for i in range(num_units):
        ids = {}
        for a in unit.GetAtoms():
            j = a.GetIdx()
            if (i > 0 and j == head) or (i < num_units - 1 and j == tail):
                continue
            ids[j] = chain.AddAtom(a)
        for bond in unit.GetBonds():
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if a in ids and b in ids:
                chain.AddBond(ids[a], ids[b], bond.GetBondType())
                chain.GetBondBetweenAtoms(ids[a], ids[b]).SetBondDir(bond.GetBondDir())
        if previous is not None:
            chain.AddBond(previous, ids[left], link)
        previous = ids[right]
    chain = chain.GetMol()
    Chem.SanitizeMol(chain)
    graph_x = [[a.GetAtomicNum() - 1, int(a.GetChiralTag())] for a in chain.GetAtoms()]
    bond_types = [
        Chem.BondType.SINGLE,
        Chem.BondType.DOUBLE,
        Chem.BondType.TRIPLE,
        Chem.BondType.AROMATIC,
    ]
    directions = [Chem.BondDir.NONE, Chem.BondDir.ENDUPRIGHT, Chem.BondDir.ENDDOWNRIGHT]
    edges, attr = [], []
    for bond in chain.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([[a, b], [b, a]])
        attr.extend(
            [
                [
                    bond_types.index(bond.GetBondType()),
                    directions.index(bond.GetBondDir()),
                ]
            ]
            * 2
        )
    return dict(
        psmi_rep=np.asarray(psmi_rep, dtype="float32").reshape(768),
        graph_x=np.array(graph_x, dtype="int64"),
        edge_index=np.array(edges, dtype="int64").reshape(-1, 2).T,
        edge_attr=np.array(attr, dtype="int64").reshape(-1, 2),
        atoms=np.array([a.GetAtomicNum() for a in unit.GetAtoms()], dtype="int64"),
        num_units=np.int64(num_units),
        key_points=np.array([left, head, right, tail]),
        torsion_edges=np.array(torsions, dtype="int64").reshape(-1, 2),
        rotate_mask=np.array(masks, dtype=bool).reshape(-1, len(template)),
        template=template,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--psmi", required=True)
    parser.add_argument("--num-units", type=int, required=True)
    parser.add_argument("--psmi-rep", required=True, help="768-dimensional NPY vector")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rep = np.load(args.psmi_rep, allow_pickle=False)
    np.savez_compressed(args.output, **make_record(args.psmi, args.num_units, rep))


if __name__ == "__main__":
    main()
