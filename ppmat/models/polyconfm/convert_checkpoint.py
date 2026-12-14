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

"""Convert an authors' PolyConFM checkpoint to a local PaddleMaterials package."""

import argparse
import tempfile
from pathlib import Path
from zipfile import ZIP_STORED
from zipfile import ZipFile

import paddle
from omegaconf import OmegaConf

from ppmat.models import build_model
from ppmat.models.polyconfm.pretrained_encoder import checkpoint_mapping


def convert(model, source, features_only=False):
    """Assign every persistent parameter/buffer with its expected dtype and layout."""
    state = model.state_dict()
    used = set()
    for key, (name, transpose) in checkpoint_mapping(model).items():
        array = source[name].detach().cpu().numpy()
        if transpose:
            array = array.T
        dest = state[key]
        if (
            tuple(dest.shape) != array.shape
            or str(dest.dtype) != f"paddle.{array.dtype}"
        ):
            raise ValueError(
                f"Incompatible source tensor {name}: {array.shape}, {array.dtype}"
            )
        dest.set_value(array.copy(order="C") if transpose else array)
        used.add(name)

    # The downstream paths skip the masked-token decoder. Paddle BatchNorm
    # tracks mean and variance but has no PyTorch batch counter.
    skipped = {"mar_decoder", "mar_decoder_embed", "mar_decoder_norm", "mar_mask_token"}
    if features_only:
        skipped.update({"mar_diff_model", "frame_score_model"})
    unexpected = {
        key
        for key in source.keys() - used
        if key.split(".")[0] not in skipped and not key.endswith(".num_batches_tracked")
    }
    if unexpected:
        raise ValueError(f"Unexpected parameters for this task: {sorted(unexpected)}")
    return len(used)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--property", help="Property code for a released fold-1 regression head"
    )
    args = parser.parse_args()
    # PyTorch is used only for offline conversion.
    import torch

    paddle.set_device("cpu")
    config = OmegaConf.load(args.config)
    name = config.Model.__class_name__
    if name == "PretrainedPolyConFMProperty":
        if args.property:
            config.Model.__init_params__.property_name = args.property
        prop = config.Model.__init_params__.property_name.lower()
        package = f"polyconfm_property_{prop}_fold1"
    else:
        if args.property:
            parser.error("--property is only valid for a property checkpoint")
        package = {
            "PretrainedPolyConFMFeatures": "polyconfm_pretrain_features",
            "PretrainedPolyConFMDesign": "polyconfm_design_o2_n2_co2",
        }[name]
    model = build_model(OmegaConf.to_container(config.Model, resolve=True))
    source = torch.load(args.source, weights_only=True, map_location="cpu", mmap=True)[
        "model"
    ]
    count = convert(model, source, name == "PretrainedPolyConFMFeatures")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir) as temp:
        root = Path(temp) / package
        ckpt = root / "checkpoints" / "best.pdparams"
        ckpt.parent.mkdir(parents=True)
        paddle.save(model.state_dict(), str(ckpt))
        yaml = root / f"{package}.yaml"
        OmegaConf.save(config, yaml)
        archive = Path(temp) / f"{package}.zip"
        with ZipFile(archive, "w", compression=ZIP_STORED) as zipped:
            for path in (yaml, ckpt):
                zipped.write(path, path.relative_to(root.parent))
        archive.replace(args.output_dir / archive.name)
    print(f"{package}: converted {count}/{len(source)} source tensors")


if __name__ == "__main__":
    main()
