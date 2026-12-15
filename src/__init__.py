import os
import re
import warnings

# scikit-learn warns when joblib runs its parallel jobs; harmless, the results do not change
_PARALLEL_WARNING = "`sklearn.utils.parallel.delayed` should be used"


def quiet_parallel_warnings():
    """Hides that one warning here and in the parallel worker processes (which start a new Python)."""
    warnings.filterwarnings("ignore", message=re.escape(_PARALLEL_WARNING), category=UserWarning)
    rule = f"ignore:{_PARALLEL_WARNING}:UserWarning"
    current = os.environ.get("PYTHONWARNINGS", "")
    if rule not in current:
        os.environ["PYTHONWARNINGS"] = f"{current},{rule}" if current else rule


quiet_parallel_warnings()