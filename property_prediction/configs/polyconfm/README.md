# PolyConFM property prediction

Predict one continuous property of a linear homopolymer per checkpoint. The encoder combines the whole-chain graph, the 768-dimensional P-SMILES feature and repeat-unit geometries. When a record contains several conformations, evaluation averages their predictions.

`property.yaml` trains the compact Paddle adaptation. `published_property.yaml` uses the architecture and fold-1 regression head from the authors' released checkpoint for one of the eight published properties.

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
python property_prediction/train.py -c property_prediction/configs/polyconfm/published_property.yaml
```

The published config selects the property with `Model.__init_params__.property_name`. Its dataset paths resolve to the matching property under `data/polyconfm/property`. The released head predicts a standardized value, so training uses standardized targets and inference converts the result back to the source label units.

## Convert a released checkpoint

Each released property checkpoint contains only one fold-1 regression head. Convert it offline in an environment with PyTorch:

```bash
python -m ppmat.models.polyconfm.convert_checkpoint \
  --source checkpoints/property_ckpt/ckpt_Egc/checkpoint.pt \
  --config property_prediction/configs/polyconfm/published_property.yaml \
  --property Egc \
  --output-dir converted
```

This creates `polyconfm_property_egc_fold1.zip` with the model YAML and `checkpoints/best.pdparams`. Loading is strict, so a checkpoint for another property is rejected instead of silently using an incompatible head.

## Predict

Use a numeric record containing the graph, P-SMILES feature and reference coordinates. Supply a trained property checkpoint and read the scalar from the `target` array in the output NPZ.

```bash
python -m ppmat.predictor.polyconfm --config property_prediction/configs/polyconfm/property.yaml \
  --checkpoint property.pdparams --input polymer.npz --output prediction.npz

python property_prediction/predict.py \
  --config_path converted/polyconfm_property_egc_fold1/polyconfm_property_egc_fold1.yaml \
  --checkpoint_path converted/polyconfm_property_egc_fold1/checkpoints/best.pdparams \
  --input_path polymer.npz \
  --input_format npz \
  --output_path results
```

The standard predictor accepts one NPZ or a directory and writes `result.csv`. For a new chain, pass its sampling record as `--input` and its generated coordinates as `--geometry geometry.npz` to the PolyConFM predictor. The [shared architecture and generation guide](../../../structure_generation/configs/polyconfm/README.md) describes the data fields, encoder weight transfer, and conformation generation workflow.
