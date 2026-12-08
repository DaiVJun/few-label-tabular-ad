# Compatibility imports for officialunsupervised density;helper bodies copied unchanged from621e97d.
from typing import Any
import numpy as np
from tabpfn import TabPFNClassifier,TabPFNRegressor
MAX_UNIQUE_VALUES_FOR_CATEGORICAL=40
MIN_SAMPLES_PER_CATEGORY=10

def get_max_num_classes(model: Any) -> int | None:
    """Infer the max number of classes a TabPFN estimator can predict in one fit.

    This is the single source of truth for the TabPFN class-count limit across
    tabpfn-extensions, so a fix here propagates everywhere (unsupervised
    classifier/regressor routing, the many-class output-coding wrapper, ...).

    The value is read from the model's inference config
    (``get_inference_config().MAX_NUMBER_OF_CLASSES``), which TabPFN exposes as
    of v8.0.0 (the minimum version this package depends on).

    Args:
        model: A (typically TabPFN) classifier instance.

    Returns:
        The maximum number of classes the model supports, or ``None`` if
        ``model`` is not a TabPFN estimator (i.e. has no inherent class limit).
    """
    if hasattr(model, "get_inference_config"):
        cfg = model.get_inference_config()
        val = getattr(cfg, "MAX_NUMBER_OF_CLASSES", None)
        if val:
            return int(val)
    return None

def infer_categorical_features(
    X: np.ndarray,
    categorical_features: list[int] | None = None,
) -> list[int]:
    """Infer which columns are categorical *features* (constraint (a) only).

    This answers a data question — "is this column categorical?" — and is
    deliberately independent of any model constraint. Whether a categorical
    column has few enough levels for a TabPFN classifier to *predict* it
    (constraint (b)) is a separate concern; derive that limit with
    ``get_max_num_classes`` and apply it at the point of use.

    A column is treated as categorical if any of these hold:
    1. It is in the caller-provided ``categorical_features`` list.
    2. It has a string/object/category dtype (pandas DataFrame).
    3. It contains string values (numpy object array).
    4. It is low-cardinality: at most ``MAX_UNIQUE_VALUES_FOR_CATEGORICAL``
       unique values, with more than ``MIN_SAMPLES_PER_CATEGORY`` samples per
       unique value on average, to avoid mislabelling columns that only look
       low-cardinality because the sample is too thin per level.

    Parameters:
        X (np.ndarray or pandas.DataFrame): The input data.
        categorical_features (list[int], optional): Initial list of categorical
            feature indices. If None, will start with an empty list.

    Returns:
        list[int]: The indices of the categorical features.
    """
    if categorical_features is None:
        categorical_features = []

    _categorical_features: list[int] = []

    # First detect based on data type (string/object features)
    is_pandas = hasattr(X, "dtypes")

    if is_pandas:
        # Handle pandas DataFrame - use pandas' own type detection
        import pandas as pd

        for i, col_name in enumerate(X.columns):
            col = X[col_name]
            # Use pandas' built-in type checks for categorical features
            if (
                pd.api.types.is_categorical_dtype(col)
                or pd.api.types.is_object_dtype(col)
                or pd.api.types.is_string_dtype(col)
            ):
                _categorical_features.append(i)
    else:
        # Handle numpy array - check if any columns contain strings
        for i in range(X.shape[1]):
            if X.dtype == object:  # Check entire array dtype
                # Try to access first non-nan value to check its type
                col = X[:, i]
                for val in col:
                    if val is not None and not (
                        isinstance(val, float) and np.isnan(val)
                    ):
                        if isinstance(val, str):
                            _categorical_features.append(i)
                            break

    # Then detect based on cardinality (constraint (a) heuristic only).
    for i in range(X.shape[-1]):
        # Skip if already identified as categorical
        if i in _categorical_features:
            continue

        # Get unique values - handle differently for pandas and numpy
        n_unique = X.iloc[:, i].nunique() if is_pandas else len(np.unique(X[:, i]))

        # Respect caller-declared categoricals unconditionally: whether such a
        # column has too many levels for a model to *predict* is a separate
        # concern (see ``get_max_num_classes``), handled at the point of use.
        if i in categorical_features:
            _categorical_features.append(i)

        # Otherwise auto-detect low-cardinality columns as categorical, but
        # only when there is enough support per level (samples / categories).
        # ``n_unique`` can be 0 for an all-NaN pandas column, so guard the ratio.
        elif (
            0 < n_unique <= MAX_UNIQUE_VALUES_FOR_CATEGORICAL
            and X.shape[0] / n_unique > MIN_SAMPLES_PER_CATEGORY
        ):
            _categorical_features.append(i)

    return _categorical_features
