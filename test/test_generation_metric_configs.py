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

from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


def test_all_3d_mattergen_variants_have_sample_metrics():
    configs = [
        path
        for path in (ROOT / "structure_generation/configs/mattergen").glob("*.yaml")
        if path.stem != "mattergen_mp20_csp"
        and not path.stem.startswith("mattergen_ml2ddb")
    ]
    assert len(configs) == 13
    for path in configs:
        config = OmegaConf.load(path)
        assert (
            config.Sample.get("metrics", {}).get("__class_name__") == "SUMMetric"
        ), path
        assert (
            config.Sample.metrics.__init_params__.reference_name == "mattergen_mp2020"
        )
        assert "reference_path" not in config.Sample.metrics.__init_params__
        assert "Metric" not in config


def test_diffcsp_ab_initio_uses_registered_sum_reference():
    config = OmegaConf.load(
        ROOT / "structure_generation/configs/diffcsp/diffcsp_mp20_ab_initio.yaml"
    )
    assert config.Sample.metrics.__class_name__ == "SUMMetric"
    assert config.Sample.metrics.__init_params__.reference_name == "mattergen_mp2020"
    assert "reference_path" not in config.Sample.metrics.__init_params__


def test_csp_configs_keep_structure_matching_metric():
    for path in (
        "structure_generation/configs/mattergen/mattergen_mp20_csp.yaml",
        "structure_generation/configs/diffcsp/diffcsp_mp20.yaml",
    ):
        metric = OmegaConf.load(ROOT / path).Sample.metrics
        assert metric["__class_name__"] == "CSPMetric"
        assert metric.__init_params__.gt_file_path == "./data/mp_20/test.csv"
