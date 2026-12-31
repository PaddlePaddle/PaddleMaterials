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

"""PaddleMaterials interface for SevenNet."""

from __future__ import annotations

import copy
from collections import OrderedDict
from collections.abc import Mapping
from collections.abc import Sequence
from copy import deepcopy
from typing import Any
from typing import Dict
from typing import List
from typing import Tuple
from typing import Type
from typing import Union

import paddle
from ase.data import atomic_numbers
from ase.data import chemical_symbols
from pgl import Graph

from ppmat.losses import HuberLoss
from ppmat.losses import L1Loss
from ppmat.losses import MSELoss
from ppmat.models.chgnet.chgnet import CutoffPolynomial
from ppmat.models.common.e3nn.math import normalize2mom
from ppmat.models.common.e3nn.o3 import FullTensorProduct
from ppmat.models.common.e3nn.o3 import Irreps
from ppmat.models.common.e3nn.o3 import SphericalHarmonics

from .geometry import BesselBasis
from .geometry import EdgeEmbedding
from .geometry import ForceStressOutputFromEdge
from .geometry import XPLORCutoff
from .layers import AtomReduce
from .layers import FCN_e3nn
from .layers import IrrepsLinear
from .layers import NequIP_interaction_block
from .layers import OnehotEmbedding
from .layers import Rescale
from .layers import SelfConnectionIntro
from .layers import SelfConnectionLinearIntro
from .layers import SelfConnectionOutro
from .layers import ShiftedSoftPlus
from .layers import SpeciesWiseRescale

ACTIVATION = {
    "relu": paddle.nn.functional.relu,
    "silu": paddle.nn.functional.silu,
    "tanh": paddle.tanh,
    "abs": paddle.abs,
    "ssp": ShiftedSoftPlus,
    "sigmoid": paddle.nn.functional.sigmoid,
    "elu": paddle.nn.functional.elu,
}

ACTIVATION_FOR_EVEN = {"ssp": ShiftedSoftPlus, "silu": paddle.nn.functional.silu}

ACTIVATION_FOR_ODD = {"tanh": paddle.tanh, "abs": paddle.abs}

ACTIVATION_DICT = {"e": ACTIVATION_FOR_EVEN, "o": ACTIVATION_FOR_ODD}

AtomGraphDataType = Dict[str, paddle.Tensor]

DEFAULT_E3_EQUIVARIANT_MODEL_CONFIG = {
    "cutoff": 4.5,
    "channel": 32,
    "irreps_manual": False,
    "lmax": 1,
    "lmax_edge": -1,
    "lmax_node": -1,
    "is_parity": True,
    "num_convolution_layer": 3,
    "radial_basis": {"radial_basis_name": "bessel"},
    "cutoff_function": {"cutoff_function_name": "poly_cut"},
    "act_radial": "silu",
    "act_scalar": {"e": "silu", "o": "tanh"},
    "act_gate": {"e": "silu", "o": "tanh"},
    "weight_nn_hidden_neurons": [64, 64],
    "conv_denominator": 20.0,
    "shift": 0.0,
    "scale": 1.0,
    "train_denominator": False,
    "train_shift_scale": False,
    "use_bias_in_linear": False,
    "readout_as_fcn": False,
    "readout_fcn_hidden_neurons": [30, 30],
    "readout_fcn_activation": "relu",
    "self_connection_type": "nequip",
    "interaction_type": "nequip",
    "_normalize_sph": True,
    "use_flash_tp": False,
    "cuequivariance_config": {},
}


def chemical_species_preprocess(
    input_chem: List[str], universal: bool = False
) -> Dict[str, Any]:
    """Create SevenNet's deterministic atomic-number-to-type mapping."""
    if universal:
        return {
            "chemical_species": chemical_symbols,
            "_chemical_species_by_atomic_number": list(range(len(chemical_symbols))),
            "_number_of_species": len(chemical_symbols),
            "_type_map": {z: z for z in range(len(chemical_symbols))},
        }
    species = sorted({element.strip() for element in input_chem if element.strip()})
    if not species:
        raise ValueError("chemical_species must contain at least one element")
    unknown = [element for element in species if element not in atomic_numbers]
    if unknown:
        raise ValueError(f"Unknown chemical species: {unknown}")
    return {
        "chemical_species": species,
        "_chemical_species_by_atomic_number": [
            atomic_numbers[element] for element in species
        ],
        "_number_of_species": len(species),
        "_type_map": {
            atomic_numbers[element]: index for index, element in enumerate(species)
        },
    }


def infer_irreps_out(
    irreps_x: Irreps,
    irreps_operand: Irreps,
    drop_l: Union[bool, int] = False,
    parity_mode: str = "full",
    fix_multiplicity: Union[bool, int] = False,
) -> Irreps:
    """Infer output irreps used by SevenNet interaction blocks."""

    if parity_mode not in ["full", "even", "sph"]:
        raise ValueError(f"Unsupported parity_mode: {parity_mode}")

    irreps_out = FullTensorProduct(
        irreps_x,
        irreps_operand,
    ).irreps_out.simplify()

    new_irreps_elem = []

    for mul, (degree, p) in irreps_out:
        elem = (mul, (degree, p))

        if drop_l is not False and degree > drop_l:
            continue

        if parity_mode == "even" and p == -1:
            continue

        if parity_mode == "sph" and p != (-1) ** degree:
            continue

        if fix_multiplicity:
            elem = (
                fix_multiplicity,
                (degree, p),
            )

        new_irreps_elem.append(elem)

    return Irreps(new_irreps_elem)


def init_model_config(config):

    model_meta = {}

    # chemical species
    if "chemical_species" not in config:
        raise ValueError("chemical_species missing")

    input_chem = config["chemical_species"]
    if isinstance(input_chem, str) and input_chem.lower() == "auto":
        raise ValueError("Set chemical_species to an element list or universal")
    elif isinstance(input_chem, str) and input_chem.lower() == "universal":
        model_meta.update(chemical_species_preprocess([], universal=True))
    else:
        if isinstance(input_chem, str):
            input_chem = [
                item
                for item in input_chem.replace("-", ",").replace(" ", ",").split(",")
                if item
            ]
        if not isinstance(input_chem, list) or not all(
            isinstance(item, str) for item in input_chem
        ):
            raise ValueError(
                "chemical_species must be 'universal', a list, "
                "or a comma-separated string"
            )
        model_meta.update(chemical_species_preprocess(input_chem))

    model_meta.update(
        {
            key: config[key] if key in config else deepcopy(default)
            for key, default in DEFAULT_E3_EQUIVARIANT_MODEL_CONFIG.items()
        }
    )
    return model_meta


class AtomGraphSequential(paddle.nn.Sequential):
    def __init__(self, modules, type_map, data_key_grad):
        for layer in modules.values():
            if not getattr(layer, "layer_instantiated", True):
                layer.instantiate()
        # Preserve layer names for compatibility with converted checkpoints.
        super().__init__(*modules.items())
        self.key_grad = data_key_grad

        species_indices = [-1] * 120
        for atomic_number, index in type_map.items():
            atomic_number = int(atomic_number)
            if not 0 <= atomic_number < len(species_indices):
                raise ValueError(
                    f"Unsupported atomic number in type map: {atomic_number}"
                )
            species_indices[atomic_number] = int(index)
        self.register_buffer(
            "z_to_onehot_tensor", paddle.to_tensor(species_indices, dtype="int64")
        )

    def set_is_batch_data(self, flag):
        for layer in self.children():
            if hasattr(layer, "_is_batch_data"):
                layer._is_batch_data = bool(flag)

    def forward(self, graph):
        atomic_numbers = graph["atomic_numbers"].astype("int64").reshape([-1])
        if paddle.any((atomic_numbers < 0) | (atomic_numbers >= 120)).item():
            raise ValueError("SevenNet input contains an invalid atomic number")
        species = paddle.gather(self.z_to_onehot_tensor, atomic_numbers)
        if paddle.any(species < 0).item():
            unknown = atomic_numbers[species < 0].numpy().tolist()
            raise ValueError(f"Unsupported atomic numbers: {unknown}")
        graph["x"] = species
        graph[self.key_grad].stop_gradient = False
        return super().forward(graph)


def init_self_connection(config: Dict[str, Any]) -> List[Tuple[Type, Type]]:
    self_connection_type_list = config["self_connection_type"]
    num_conv = config["num_convolution_layer"]
    if isinstance(self_connection_type_list, str):
        self_connection_type_list = [self_connection_type_list] * num_conv
    io_pair_list = []
    for sc_type in self_connection_type_list:
        if sc_type == "none":
            io_pair = None
        elif sc_type == "nequip":
            io_pair = SelfConnectionIntro, SelfConnectionOutro
        elif sc_type == "linear":
            io_pair = SelfConnectionLinearIntro, SelfConnectionOutro
        else:
            raise ValueError(f"Unknown self_connection_type found: {sc_type}")
        io_pair_list.append(io_pair)
    return io_pair_list


def init_edge_embedding(config: Dict[str, Any]) -> EdgeEmbedding:
    _cutoff_param = {"cutoff_length": config["cutoff"]}
    rbf, env, sph = None, None, None
    rbf_dct = copy.deepcopy(config["radial_basis"])
    rbf_dct.update(_cutoff_param)
    rbf_name = rbf_dct.pop("radial_basis_name")
    if rbf_name == "bessel":
        rbf = BesselBasis(**rbf_dct)
    envelop_dct = copy.deepcopy(config["cutoff_function"])
    envelop_dct.update(_cutoff_param)
    envelop_name = envelop_dct.pop("cutoff_function_name")
    if envelop_name == "poly_cut":
        cutoff = envelop_dct.pop("cutoff_length")
        cutoff_coeff = envelop_dct.pop("poly_cut_p_value", 6)
        if envelop_dct:
            raise ValueError(
                f"Unknown polynomial cutoff options: {sorted(envelop_dct)}"
            )
        env = CutoffPolynomial(cutoff=cutoff, cutoff_coeff=cutoff_coeff)
    elif envelop_name == "XPLOR":
        env = XPLORCutoff(**envelop_dct)
    lmax_edge = config["lmax"]
    if config["lmax_edge"] > 0:
        lmax_edge = config["lmax_edge"]
    parity = -1 if config["is_parity"] else 1
    _normalize_sph = config["_normalize_sph"]
    sph = SphericalHarmonics(
        Irreps.spherical_harmonics(lmax_edge, parity),
        normalize=_normalize_sph,
        normalization="component",
        irreps_in=Irreps("1x1o" if parity == -1 else "1x1e"),
    )
    return EdgeEmbedding(basis_module=rbf, cutoff_module=env, spherical_module=sph)


def init_feature_reduce(config: Dict[str, Any], irreps_x: Irreps) -> OrderedDict:
    layers = OrderedDict()
    if config["readout_as_fcn"] is False:
        hidden_irreps = Irreps([(irreps_x.dim // 2, (0, 1))])
        layers.update(
            {
                "reduce_input_to_hidden": IrrepsLinear(
                    irreps_x,
                    hidden_irreps,
                    data_key_in="x",
                    biases=config["use_bias_in_linear"],
                ),
                "reduce_hidden_to_energy": IrrepsLinear(
                    hidden_irreps,
                    Irreps([(1, (0, 1))]),
                    data_key_in="x",
                    data_key_out="scaled_atomic_energy",
                    biases=config["use_bias_in_linear"],
                ),
            }
        )
    else:
        act = ACTIVATION[config["readout_fcn_activation"]]
        hidden_neurons = config["readout_fcn_hidden_neurons"]
        layers.update(
            {
                "readout_FCN": FCN_e3nn(
                    dim_out=1,
                    hidden_neurons=hidden_neurons,
                    activation=act,
                    data_key_in="x",
                    data_key_out="scaled_atomic_energy",
                    irreps_in=irreps_x,
                )
            }
        )
    return layers


def init_shift_scale(
    config: Dict[str, Any],
) -> Union[Rescale, SpeciesWiseRescale]:
    # for mm, ex, shift: modal_idx -> shifts
    shift_scale = []
    train_shift_scale = config["train_shift_scale"]
    type_map = config["_type_map"]

    # in case of modal, shift or scale has more dims [][]
    # correct typing (I really want static python)
    for s in (config["shift"], config["scale"]):
        if hasattr(s, "tolist"):  # array-like object
            s = s.tolist()
        if isinstance(s, dict):
            s = {k: v.tolist() if hasattr(v, "tolist") else v for k, v in s.items()}
        if isinstance(s, list) and len(s) == 1:
            s = s[0]
        shift_scale.append(s)
    shift, scale = shift_scale

    rescale_module = None
    if all([isinstance(s, float) for s in shift_scale]):
        rescale_module = Rescale(shift, scale, train_shift_scale=train_shift_scale)
    elif any([isinstance(s, list) for s in shift_scale]):
        rescale_module = SpeciesWiseRescale.from_mappers(  # type: ignore
            shift, scale, type_map=type_map, train_shift_scale=train_shift_scale
        )
    else:
        raise ValueError("shift, scale should be list of float or float")

    return rescale_module


def build_E3_equivariant_model(
    config: dict, parallel: bool = False
) -> AtomGraphSequential:
    """
    output shapes (w/o batch)

    PRED_TOTAL_ENERGY: (),
    ATOMIC_ENERGY: (natoms, 1),  # intended
    PRED_FORCE: (natoms, 3),
    PRED_STRESS: (6,),

    for data w/o cell volume, pred_stress has garbage values
    """
    if parallel or config.get("use_modality", False):
        raise NotImplementedError(
            "SevenNet supports single-model, single-fidelity execution"
        )
    layers = OrderedDict()
    num_species = config["_number_of_species"]
    feature_multiplicity = config["channel"]
    num_convolution_layer = config["num_convolution_layer"]
    interaction_type = config["interaction_type"]
    use_bias_in_linear = config["use_bias_in_linear"]
    lmax_node = config["lmax"]
    if config["lmax_node"] > 0:
        lmax_node = config["lmax_node"]
    act_radial = ACTIVATION[config["act_radial"]]
    self_connection_pair_list = init_self_connection(config)
    irreps_manual = None
    if config["irreps_manual"] is not False:
        irreps_manual = config["irreps_manual"]
        try:
            irreps_manual = [Irreps(irr) for irr in irreps_manual]
            assert len(irreps_manual) == num_convolution_layer + 1
        except Exception:
            raise RuntimeError("invalid irreps_manual input given")
    conv_denominator = config["conv_denominator"]
    if not isinstance(conv_denominator, list):
        conv_denominator = [conv_denominator] * num_convolution_layer
    train_conv_denominator = config["train_denominator"]
    edge_embedding = init_edge_embedding(config)
    irreps_filter = edge_embedding.spherical.irreps_out
    radial_basis_num = edge_embedding.basis_function.num_basis
    layers.update({"edge_embedding": edge_embedding})
    one_hot_irreps = Irreps(f"{num_species}x0e")
    irreps_x = (
        Irreps(f"{feature_multiplicity}x0e")
        if irreps_manual is None
        else irreps_manual[0]
    )
    layers.update(
        {
            "onehot_idx_to_onehot": OnehotEmbedding(
                num_classes=num_species,
                data_key_x="x",
                data_key_out="x",
                data_key_save="atom_type",
                data_key_additional="node_attr",
            ),
            "onehot_to_feature_x": IrrepsLinear(
                irreps_in=one_hot_irreps,
                irreps_out=irreps_x,
                data_key_in="x",
                biases=use_bias_in_linear,
            ),
        }
    )
    weight_nn_hidden = config["weight_nn_hidden_neurons"]
    weight_nn_layers = [radial_basis_num] + weight_nn_hidden
    param_interaction_block = {
        "irreps_filter": irreps_filter,
        "weight_nn_layers": weight_nn_layers,
        "train_conv_denominator": train_conv_denominator,
        "act_radial": act_radial,
        "bias_in_linear": use_bias_in_linear,
        "num_species": num_species,
    }
    interaction_builder = None
    if interaction_type in ["nequip"]:
        act_scalar = {}
        act_gate = {}
        for k, v in config["act_scalar"].items():
            act_scalar[k] = ACTIVATION_DICT[k][v]
        for k, v in config["act_gate"].items():
            act_gate[k] = ACTIVATION_DICT[k][v]
        param_interaction_block.update({"act_scalar": act_scalar, "act_gate": act_gate})
    if interaction_type == "nequip":
        interaction_builder = NequIP_interaction_block
    else:
        raise ValueError(f"Unknown interaction type: {interaction_type}")
    for t in range(num_convolution_layer):
        param_interaction_block.update(
            {
                "irreps_x": irreps_x,
                "t": t,
                "conv_denominator": conv_denominator[t],
                "self_connection_pair": self_connection_pair_list[t],
            }
        )
        if interaction_type == "nequip":
            parity_mode = "full"
            fix_multiplicity = False
            if t == num_convolution_layer - 1:
                lmax_node = 0
                parity_mode = "even"
            irreps_out = (
                infer_irreps_out(
                    irreps_x,
                    irreps_filter,
                    lmax_node,
                    parity_mode,
                    fix_multiplicity=feature_multiplicity,
                )
                if irreps_manual is None
                else irreps_manual[t + 1]
            )
            irreps_out_tp = infer_irreps_out(
                irreps_x, irreps_filter, irreps_out.lmax, parity_mode, fix_multiplicity
            )
        else:
            raise ValueError(f"Unknown interaction type: {interaction_type}")
        param_interaction_block.update(
            {"irreps_out_tp": irreps_out_tp, "irreps_out": irreps_out}
        )
        layers.update(interaction_builder(**param_interaction_block))
        irreps_x = irreps_out
    layers.update(init_feature_reduce(config, irreps_x))
    layers.update(
        {
            "rescale_atomic_energy": init_shift_scale(config),
            "reduce_total_enegy": AtomReduce(
                data_key_in="atomic_energy", data_key_out="inferred_total_energy"
            ),
        }
    )
    gradient_module = ForceStressOutputFromEdge()
    grad_key = gradient_module.get_grad_key()
    layers.update({"force_output": gradient_module})
    model = AtomGraphSequential(
        layers, type_map=config["_type_map"], data_key_grad=grad_key
    )
    # Upstream e3nn uses a different random stream to estimate these
    # constants. Apply its values only to this model, including radial MLPs.
    factors = {
        "silu": 1.679176792398942,
        "tanh": 1.5937334472592695,
        "relu": 1.4163393446331367,
        "abs": 1.001110600838467,
    }
    for layer in model.sublayers():
        if isinstance(layer, normalize2mom):
            name = getattr(layer.f, "__name__", layer.f.__class__.__name__).lower()
            if name in factors:
                layer.cst = factors[name]
                layer._is_id = abs(layer.cst - 1.0) < 1e-4
    return model


EV_A3_TO_GPA = 160.21766208


class SevenNet(paddle.nn.Layer):
    """SevenNet interatomic potential for PaddleMaterials.

    The internal SevenNet core keeps its native physical outputs:

    - total energy: eV
    - force: eV / Angstrom
    - stress: eV / Angstrom^3 in 6-component Voigt form

    The PaddleMaterials training interface exposes:

    - energy_per_atom: eV / atom
    - force: eV / Angstrom
    - stress: tensile-positive GPa in [B, 3, 3] form
    """

    def __init__(
        self,
        model_config: dict,
        parallel: bool = False,
        auto_batch: bool = True,
        property_names: Sequence[str] = (
            "energy_per_atom",
            "force",
            "stress",
        ),
        loss_type: str = "huber_loss",
        huber_loss_delta: float = 0.01,
        loss_weights: dict | None = None,
        vocab: dict | None = None,
    ):
        super().__init__()
        if parallel:
            raise NotImplementedError(
                "SevenNet currently supports only the serial model"
            )

        if not isinstance(
            model_config,
            Mapping,
        ):
            raise TypeError(
                "model_config must be a mapping, "
                f"but got {type(model_config).__name__}."
            )

        config = copy.deepcopy(dict(model_config))
        if vocab is not None:
            atom_vocab = vocab["atom"]
            if atom_vocab["type"] != "element":
                raise ValueError("SevenNet requires an element vocabulary")
            config["chemical_species"] = list(atom_vocab["tokens"])
            config = init_model_config(config)
            config.update(
                chemical_species=list(atom_vocab["tokens"]),
                _chemical_species_by_atomic_number=[
                    atom_vocab["id_to_atomic_number"][index]
                    for index in range(len(atom_vocab["tokens"]))
                ],
                _number_of_species=len(atom_vocab["tokens"]),
                _type_map=dict(atom_vocab["atomic_number_to_id"]),
            )

        if "_type_map" not in config or "_number_of_species" not in config:
            config = init_model_config(config)

        type_map = config.get("_type_map")

        if isinstance(
            type_map,
            dict,
        ):
            try:
                config["_type_map"] = {
                    int(key): int(value) for key, value in type_map.items()
                }
            except (
                TypeError,
                ValueError,
            ):
                pass

        config["use_flash_tp"] = False

        self.model_config = config

        self.parallel = bool(parallel)

        self.auto_batch = bool(auto_batch)

        self._manual_batch_mode = False

        self.property_names = list(property_names)

        supported = {
            "energy_per_atom",
            "force",
            "stress",
        }

        unsupported = set(self.property_names) - supported

        if unsupported:
            raise ValueError(
                "Unsupported SevenNet properties: " f"{sorted(unsupported)}"
            )

        default_weights = {
            "energy_per_atom": 1.0,
            "force": 1.0,
            "stress": 0.01,
        }

        if loss_weights is not None:
            default_weights.update(loss_weights)

        self.loss_weights_dict = {
            key: float(default_weights[key]) for key in self.property_names
        }

        self.loss_type = loss_type

        if loss_type in {
            "huber_loss",
            "smooth_l1_loss",
            "Huber",
        }:
            self.loss_fn = HuberLoss(delta=huber_loss_delta)

        elif loss_type in {
            "mse_loss",
            "mse",
        }:
            self.loss_fn = MSELoss()

        elif loss_type in {
            "l1_loss",
            "l1",
        }:
            self.loss_fn = L1Loss()

        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

        self.huber_loss_delta = float(huber_loss_delta)

        self.core = build_E3_equivariant_model(
            config,
            parallel=self.parallel,
        )

    def set_is_batch_data(
        self,
        is_batch_data: bool,
    ):
        self._manual_batch_mode = bool(is_batch_data)

        self.core.set_is_batch_data(self._manual_batch_mode)

    def _resolve_batch_mode(
        self,
        data,
    ) -> bool:

        if self.auto_batch:

            if "batch" not in data:
                return False

            batch = data["batch"]

            if batch is None:
                return False

            if hasattr(
                batch,
                "shape",
            ):
                shape = tuple(batch.shape)

                if len(shape) == 0:
                    return False

                if shape[0] == 0:
                    return False

            return True

        return self._manual_batch_mode

    def _prepare_data(self, data):
        """Map the shared PGL graph fields to the SevenNet core input."""
        graph = data["graph"] if isinstance(data, Mapping) and "graph" in data else data
        if isinstance(graph, Graph):
            graph = graph.tensor()
            lattice = graph.node_feat["lattice"]
            prepared = {
                "atomic_numbers": graph.node_feat["atom_types"].reshape([-1]),
                "edge_index": graph.edges.transpose([1, 0]),
                "edge_vec": graph.edge_feat["bond_vec"],
                "num_atoms": graph.node_feat["num_atoms"].reshape([-1]),
                "cell_volume": paddle.abs(paddle.linalg.det(lattice)).reshape([-1]),
            }
            if graph.num_graph > 1:
                prepared["batch"] = graph.graph_node_id
            else:
                prepared["cell_volume"] = prepared["cell_volume"].squeeze(0)
        elif isinstance(graph, Mapping):
            prepared = dict(graph)
        elif hasattr(graph, "to_dict"):
            prepared = graph.to_dict()
        else:
            raise TypeError("SevenNet requires a PGL graph or a graph mapping.")

        # Clone only the derivative input so prediction does not mutate the
        # cached graph or interfere with another model using the same graph.
        edge_vec = prepared["edge_vec"]
        if isinstance(edge_vec, paddle.Tensor):
            edge_vec = edge_vec.astype("float32").detach()
        else:
            edge_vec = paddle.to_tensor(edge_vec, dtype="float32")
        edge_vec.stop_gradient = False
        prepared["edge_vec"] = edge_vec
        return prepared

    def _forward(
        self,
        data,
    ):
        """Run native SevenNet core.

        Returns native SevenNet units so that numerical parity with the
        upstream model remains directly testable.
        """

        prepared = self._prepare_data(data)

        is_batch_data = self._resolve_batch_mode(prepared)

        self.core.set_is_batch_data(is_batch_data)

        output = self.core(prepared)

        return {
            "energy": output["inferred_total_energy"],
            "force": output["inferred_force"],
            "stress": output["inferred_stress"],
        }

    @staticmethod
    def _stress_voigt_to_matrix(
        stress,
    ):
        """Convert SevenNet [xx, yy, zz, xy, yz, xz] to [B, 3, 3]."""

        squeeze = False

        if stress.ndim == 1:

            stress = stress.reshape([1, 6])

            squeeze = True

        if stress.ndim != 2 or stress.shape[-1] != 6:
            raise ValueError(
                "SevenNet stress must have shape "
                "[6] or [B, 6], "
                f"but got {tuple(stress.shape)}."
            )

        xx = stress[:, 0]
        yy = stress[:, 1]
        zz = stress[:, 2]
        xy = stress[:, 3]
        yz = stress[:, 4]
        xz = stress[:, 5]

        row0 = paddle.stack(
            [
                xx,
                xy,
                xz,
            ],
            axis=-1,
        )

        row1 = paddle.stack(
            [
                xy,
                yy,
                yz,
            ],
            axis=-1,
        )

        row2 = paddle.stack(
            [
                xz,
                yz,
                zz,
            ],
            axis=-1,
        )

        matrix = paddle.stack(
            [
                row0,
                row1,
                row2,
            ],
            axis=1,
        )

        if squeeze:
            return matrix[0]

        return matrix

    def _to_training_predictions(
        self,
        data,
        raw_prediction,
    ):
        """Convert native outputs to the standard batched potential interface."""

        total_energy = raw_prediction["energy"].reshape([-1])

        graph = data.get("graph", data) if isinstance(data, Mapping) else data
        if isinstance(graph, Graph):
            num_atoms = graph.node_feat["num_atoms"]
        elif isinstance(graph, Mapping):
            num_atoms = graph["num_atoms"]
        else:
            num_atoms = graph.to_dict()["num_atoms"]

        if not isinstance(
            num_atoms,
            paddle.Tensor,
        ):
            num_atoms = paddle.to_tensor(num_atoms)

        num_atoms = num_atoms.reshape([-1]).astype(total_energy.dtype)

        if total_energy.shape[0] != num_atoms.shape[0]:
            raise ValueError(
                "Energy / num_atoms batch mismatch: "
                f"energy={tuple(total_energy.shape)}, "
                f"num_atoms={tuple(num_atoms.shape)}"
            )

        energy_per_atom = (total_energy / num_atoms).reshape([-1, 1])

        stress_gpa = (
            -self._stress_voigt_to_matrix(raw_prediction["stress"]) * EV_A3_TO_GPA
        ).reshape([-1, 3, 3])

        return {
            "energy_per_atom": energy_per_atom,
            "force": raw_prediction["force"],
            "stress": stress_gpa,
        }

    @staticmethod
    def _align_label_shape(
        label,
        pred,
        property_name,
    ):

        if not isinstance(
            label,
            paddle.Tensor,
        ):
            label = paddle.to_tensor(label)

        label = label.astype(pred.dtype)

        if tuple(label.shape) == tuple(pred.shape):
            return label

        if label.numel() == pred.numel():

            return label.reshape(pred.shape)

        raise ValueError(
            f"Shape mismatch for {property_name}: "
            f"label={tuple(label.shape)}, "
            f"prediction={tuple(pred.shape)}"
        )

    def forward(
        self,
        data,
        return_loss: bool = True,
        return_prediction: bool = True,
    ):
        """PaddleMaterials training / evaluation interface."""

        if not (return_loss or return_prediction):
            raise ValueError(
                "At least one of return_loss or " "return_prediction must be True."
            )

        raw_prediction = self._forward(data)

        property_prediction = self._to_training_predictions(
            data,
            raw_prediction,
        )

        loss_dict = {}

        if return_loss:

            total_loss = None

            for property_name in self.property_names:

                if property_name not in data:
                    raise KeyError(
                        f"Training label " f"'{property_name}' " "is missing."
                    )

                pred = property_prediction[property_name]

                label = self._align_label_shape(
                    data[property_name],
                    pred,
                    property_name,
                )

                valid_mask = ~paddle.isnan(label)

                valid_label = paddle.masked_select(
                    label,
                    valid_mask,
                )

                valid_pred = paddle.masked_select(
                    pred,
                    valid_mask,
                )

                if valid_label.numel() == 0:
                    continue

                loss_property = self.loss_fn(valid_pred, valid_label)

                loss_dict[property_name] = loss_property

                weighted = loss_property * self.loss_weights_dict[property_name]

                total_loss = weighted if total_loss is None else total_loss + weighted

            if total_loss is None:
                raise ValueError(
                    "No valid training labels " "were found in this batch."
                )

            loss_dict["loss"] = total_loss

        prediction = {}

        if return_prediction:

            for property_name in self.property_names:
                prediction[property_name] = property_prediction[property_name]

        return {
            "loss_dict": loss_dict,
            "pred_dict": prediction,
        }

    def predict(
        self,
        samples,
    ):
        """Predict native SevenNet energy / force / stress.

        Force and stress require automatic differentiation, therefore this
        method must not be globally wrapped by paddle.no_grad().
        """

        is_sequence = isinstance(
            samples,
            (
                list,
                tuple,
            ),
        )

        sample_list = list(samples) if is_sequence else [samples]

        results = []

        for sample in sample_list:

            prediction = self._forward(sample)

            result = {key: value.numpy() for key, value in prediction.items()}

            results.append(result)

        return results if is_sequence else results[0]
