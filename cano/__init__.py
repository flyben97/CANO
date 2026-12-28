"""CANO: Cross-Layer Adaptive Neural Operator."""
from .api import CHECKPOINT_REGISTRY, list_checkpoints, load_operator, make_optimizer
from .conv import CanoConvOperator, CanoConvOptimizer, partition_conv_params
from .dedicated import CanoOperator, CanoOptimizer
from .spectral import NS5_COEFFS, batched_poly_bmm, infer_matrix_role, partition_params
from .utils import FastBatchedMuon, TailWeightEMA, U_TOKEN_DIM, set_seed

__all__ = [
    "CHECKPOINT_REGISTRY",
    "CanoConvOperator",
    "CanoConvOptimizer",
    "CanoOperator",
    "CanoOptimizer",
    "FastBatchedMuon",
    "NS5_COEFFS",
    "TailWeightEMA",
    "U_TOKEN_DIM",
    "batched_poly_bmm",
    "infer_matrix_role",
    "list_checkpoints",
    "load_operator",
    "make_optimizer",
    "partition_conv_params",
    "partition_params",
    "set_seed",
]
__version__ = "1.0.0"
