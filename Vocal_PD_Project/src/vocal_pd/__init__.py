# src/vocal_pd/__init__.py
"""
Vocal_PD package (Dual-pipeline PD voice classification)

Pipeline 1 (classic): handcrafted features + traditional ML
Pipeline 2 (novel): log-mel spectrograms + deep learning (transfer learning)
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("vocal_pd")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = ["__version__"]