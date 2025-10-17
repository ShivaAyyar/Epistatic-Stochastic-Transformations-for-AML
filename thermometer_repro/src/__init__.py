""" NOTE: ALL CODE WRITTEN WITH ChatGPT
src package initializer for the thermometer encoding reproduction project.

This file exposes commonly-used classes and functions so notebooks can do:
    from src import MadryCNN, thermometer_encode, pgd_attack

It imports modules if present and fails gracefully if you haven't created
all helper modules yet during incremental development.
"""

__all__ = []

# Try to import model classes
try:
    from .models import MadryCNN, ThermometerCNN, SimpleCNN  # type: ignore
    __all__.extend(["MadryCNN", "ThermometerCNN", "SimpleCNN"])
except Exception:
    # models.py might not exist yet while you're iterating in notebooks — that's fine
    pass

# Thermometer encoding helpers
try:
    from .thermometer_encoding import thermometer_encode, encode_to_onehot, onehot_to_flat, allowed_buckets_mask  # type: ignore
    __all__.extend(["thermometer_encode", "encode_to_onehot", "onehot_to_flat", "allowed_buckets_mask"])
except Exception:
    pass

# Attacks and evaluation helpers
try:
    from .attacks import (
        pgd_attack,
        fgsm_attack,
        dga_attack,
        ls_pga_attack,
        evaluate_dga,
        evaluate_ls_pga,
    )  # type: ignore
    __all__.extend(["pgd_attack", "fgsm_attack", "dga_attack", "ls_pga_attack", "evaluate_dga", "evaluate_ls_pga"])
except Exception:
    pass

# Utility functions (e.g., seeding, file helpers)
try:
    from .utils import seed_everything, ensure_dir, bucket_centers  # type: ignore
    __all__.extend(["seed_everything", "ensure_dir", "bucket_centers"])
except Exception:
    pass

# Clean up namespace
#del Exception
