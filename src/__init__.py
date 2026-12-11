import warnings

# scikit-learn warns when joblib runs its parallel jobs; harmless, the results do not change
warnings.filterwarnings(
    "ignore",
    message=r"`sklearn\.utils\.parallel\.delayed` should be used",
    category=UserWarning,
)