"""QCRL surrogate model scaffolding."""

from .evaluator import EvaluationResult, compute_regression_metrics, evaluate_qcrl_model
from .model import (
    LinearZExpectationReadoutHead,
    ModelSpec,
    ObservableSpec,
    SingleObservableReadoutHead,
    SurrogateModel,
    build_model_spec,
)
from .predictor import CallableSurrogateModel, load_surrogate_predictor
from .trainer import (
    PreparedTrainingContext,
    prepare_training_context,
    summarize_training_context,
)

__all__ = [
    "CallableSurrogateModel",
    "EvaluationResult",
    "LinearZExpectationReadoutHead",
    "ModelSpec",
    "ObservableSpec",
    "PreparedTrainingContext",
    "SingleObservableReadoutHead",
    "SurrogateModel",
    "build_model_spec",
    "compute_regression_metrics",
    "evaluate_qcrl_model",
    "load_surrogate_predictor",
    "prepare_training_context",
    "summarize_training_context",
]
