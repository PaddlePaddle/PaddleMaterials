import importlib

import paddle
import paddle.nn.functional as F

from ppmat.utils.scatter import scatter

o3 = importlib.import_module(
    "ppmat.models.common.e3nn.o3"
)


class TensorProductConvLayer(paddle.nn.Layer):

    def __init__(
        self,
        in_irreps,
        sh_irreps,
        out_irreps,
        n_edge_features,
        residual=True,
    ):
        super().__init__()

        self.in_irreps = in_irreps
        self.out_irreps = out_irreps
        self.sh_irreps = sh_irreps
        self.residual = residual

        self.tp = o3.FullyConnectedTensorProduct(
            in_irreps,
            sh_irreps,
            out_irreps,
            shared_weights=False,
        )

        self.fc = paddle.nn.Sequential(
            paddle.nn.Linear(
                n_edge_features,
                n_edge_features,
            ),
            paddle.nn.Softplus(),
            paddle.nn.Linear(
                n_edge_features,
                self.tp.weight_numel,
            ),
        )

    def forward(
        self,
        node_attr,
        edge_index,
        edge_attr,
        edge_sh,
        out_nodes=None,
        reduce="mean",
    ):

        edge_src = edge_index[0]
        edge_dst = edge_index[1]

        tp_out = self.tp(
            node_attr[edge_dst],
            edge_sh,
            self.fc(edge_attr),
        )

        if out_nodes is None:
            out_nodes = node_attr.shape[0]

        out = scatter(
            tp_out,
            edge_src,
            dim=0,
            dim_size=out_nodes,
            reduce=reduce,
        )

        if self.residual:

            padding = (
                out.shape[-1] - node_attr.shape[-1]
            )

            if padding < 0:
                raise ValueError(
                    "Residual output dimension must "
                    "not be smaller than input dimension."
                )

            if padding > 0:
                zeros = paddle.zeros(
                    [node_attr.shape[0], padding],
                    dtype=node_attr.dtype,
                )

                padded = paddle.concat(
                    [node_attr, zeros],
                    axis=-1,
                )
            else:
                padded = node_attr

            out = out + padded

        return out


class ComformerConvEqui(paddle.nn.Layer):

    def __init__(
        self,
        in_channels,
        edge_dim=None,
        ns=16,
        nv=2,
        residual=True,
    ):
        super().__init__()

        if edge_dim is None:
            raise ValueError(
                "edge_dim must be specified."
            )

        irrep_seq = [
            f"{ns}x0e",
            f"{ns}x0e + {nv}x1o + {nv}x2e",
            (
                f"{ns}x0e + {nv}x1o + "
                f"{nv}x1e + {nv}x2e + {nv}x2o"
            ),
            (
                "1x0e + 1x0o + 1x1e + 1x1o + "
                "1x2e + 1x2o + 1x3e + 1x3o"
            ),
        ]

        self.ns = ns
        self.nv = nv

        self.node_linear = paddle.nn.Linear(
            in_channels,
            ns,
        )

        self.sh = "1x0e + 1x1o + 1x2e"

        self.nlayer_1 = TensorProductConvLayer(
            in_irreps=irrep_seq[0],
            sh_irreps=self.sh,
            out_irreps=irrep_seq[1],
            n_edge_features=edge_dim,
            residual=residual,
        )

        self.nlayer_2 = TensorProductConvLayer(
            in_irreps=irrep_seq[1],
            sh_irreps=self.sh,
            out_irreps=irrep_seq[2],
            n_edge_features=edge_dim,
            residual=False,
        )

        self.nlayer_3 = TensorProductConvLayer(
            in_irreps=irrep_seq[2],
            sh_irreps=self.sh,
            out_irreps=irrep_seq[3],
            n_edge_features=edge_dim,
            residual=False,
        )

    def forward(
        self,
        data,
        node_feature,
        edge_index,
        edge_feature,
    ):

        edge_vec = data.edge_attr

        edge_irr = o3.spherical_harmonics(
            self.sh,
            edge_vec,
            normalize=True,
            normalization="component",
        )

        node_feature = self.node_linear(
            node_feature
        )

        node_feature = self.nlayer_1(
            node_feature,
            edge_index,
            edge_feature,
            edge_irr,
        )

        node_feature = self.nlayer_2(
            node_feature,
            edge_index,
            edge_feature,
            edge_irr,
        )

        node_feature = self.nlayer_3(
            node_feature,
            edge_index,
            edge_feature,
            edge_irr,
        )

        return node_feature
