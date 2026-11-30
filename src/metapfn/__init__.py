"""metapfn - a from-scratch re-implementation of
Wang & Lera (2025), "Meta-learning for return prediction in shifting market regimes",
Journal of Financial Markets, 101042.
"""
# torch must be imported before lightgbm: on macOS the two ship different OpenMP
# runtimes and importing lightgbm first makes torch's first matmul abort.
import torch  # noqa: F401

__version__ = "1.0.0"
