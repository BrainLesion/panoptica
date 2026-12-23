"""Vendored copy of DeepMind's surface-distance package.

See NOTICE.md in this folder for source, commit and license.
"""

from panoptica.metrics._deepmind_surface_distance.metrics import (
    compute_surface_dice_at_tolerance,
    compute_surface_distances,
)

__all__ = ["compute_surface_distances", "compute_surface_dice_at_tolerance"]
