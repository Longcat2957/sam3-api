"""SAM 3 API service package.

Only model-independent contracts live in the initial scaffold. The model core
is introduced after the upstream inference trace and parity fixtures are fixed.
"""

from sam3_api.constants import PACKAGE_VERSION

__all__ = ["PACKAGE_VERSION"]
