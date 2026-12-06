# PolyConFM property prediction

Predict one continuous property of a linear homopolymer per checkpoint. The encoder combines the whole-chain graph, the 768-dimensional P-SMILES feature and repeat-unit geometries. When a record contains several conformations, evaluation averages their predictions.

## Prepare and train

Run the commands from the repository root with `PYTHONPATH=.` or an installed PaddleMaterials package. Convert each released property split in an environment that can read its original LMDB/PyG records. For example, using the first Egc fold:

```bash
for split in train valid; do
  output_split=$split
  if [ "$split" = valid ]; then output_split=val; fi
  python ppmat/datasets/convert_polyconfm.py property \
    "datasets/property_dataset/dataset_Egc/dataset_Egc_fold_1/${split}.lmdb" \
    "data/polyconfm/property/${output_split}"
done
python property_prediction/train.py -c property_prediction/configs/polyconfm/property.yaml
```

## Predict

Use a numeric record containing the graph, P-SMILES feature and reference coordinates. Supply a trained property checkpoint and read the scalar from the `target` array in the output NPZ.

```bash
python -m ppmat.predictor.polyconfm --config property_prediction/configs/polyconfm/property.yaml \
  --checkpoint property.pdparams --input polymer.npz --output prediction.npz
```

For a new chain, pass its sampling record as `--input` and its generated coordinates as `--geometry geometry.npz`. The [shared architecture and generation guide](../../../structure_generation/configs/polyconfm/README.md) describes the data fields, encoder weight transfer, and conformation generation workflow.
