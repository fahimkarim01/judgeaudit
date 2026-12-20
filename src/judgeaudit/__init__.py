"""judgeaudit: statistical audit of LLM judges."""
from .agreement import disagreement_matrix, krippendorff_alpha
from .altra import AltraResult, altra_test

__all__ = ["altra_test", "AltraResult", "krippendorff_alpha", "disagreement_matrix"]
__version__ = "0.1.0"
