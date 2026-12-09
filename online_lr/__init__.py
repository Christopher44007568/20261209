"""Online linear regression with out-of-order features and delayed labels.

The package only depends on the Python standard library so it runs in
restricted environments.  See :mod:`online_lr.model` for the public API and
``README.md`` for the numerical and data contracts.
"""

from .model import OnlineLinearRegression
from .batch import batch_linear_regression, NaiveRefitRegressor

__all__ = [
    "OnlineLinearRegression",
    "NaiveRefitRegressor",
    "batch_linear_regression",
]

__version__ = "1.0.0"
