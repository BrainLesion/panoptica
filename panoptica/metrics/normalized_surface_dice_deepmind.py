"""Normalized Surface Dice, DeepMind reference implementation (NSD_DM)."""

import warnings

import numpy as np

from panoptica.metrics._deepmind_surface_distance import (
    compute_surface_dice_at_tolerance,
    compute_surface_distances,
)


def _compute_normalized_surface_dice_deepmind(
    reference,
    prediction,
    voxelspacing=None,
    tolerance_mm=None,
    *args,
    **kwargs,
) -> float:
    """
    Computes the Surface Dice at a tolerance between two masks, using DeepMind's reference implementation.
    Vendored from https://github.com/google-deepmind/surface-distance (see panoptica/metrics/_deepmind_surface_distance/NOTICE.md).
    Original paper: Nikolov et al., "Clinically Applicable Segmentation of Head and Neck Anatomy for Radiotherapy", JMIR 2021 (arXiv:1809.04430).

    Unlike Metric.NSD, the surface is not the set of border voxels. It is built from surface elements ("surfels"):
    every 2x2 (2D) or 2x2x2 (3D) voxel neighbourhood the boundary passes through contributes one surfel, located on
    the voxel corner grid, whose contour length (2D) or area (3D) in physical units comes from a marching-squares /
    marching-cubes lookup table. The score is the area-weighted fraction of both surfaces lying within the tolerance
    of the other surface:

        (sum of ref surfel areas with distance <= tolerance + sum of pred surfel areas with distance <= tolerance)
        / (total ref surfel area + total pred surfel area)

    Anisotropic voxels are supported: voxelspacing scales both the distances and the surfel areas.
    Only 2D and 3D masks are supported.

    Args:
        reference (np.ndarray): The reference mask (non-zero is foreground)
        prediction (np.ndarray): The prediction mask (non-zero is foreground)
        voxelspacing (tuple[float, ...] | None, optional): The voxel spacing per axis, in the same axis order as the arrays. If None, unit spacing is used. Defaults to None.
        tolerance_mm (float | None, optional): The tolerance for the surface distance in real world coordinates (the unit of voxelspacing). If None, the minimum voxel spacing is used, as in Metric.NSD. If voxelspacing is None, the tolerance is set to 0.5. Defaults to None.

    Raises:
        ValueError: If the masks are not 2D or 3D.

    Returns:
        float: The surface dice in [0, 1]. NaN if both masks are empty.
    """
    reference = np.asarray(reference).astype(bool)
    prediction = np.asarray(prediction).astype(bool)
    if reference.ndim not in (2, 3):
        raise ValueError(
            f"NSD_DM (DeepMind Surface Dice) only supports 2D and 3D masks, got {reference.ndim}D with shape {reference.shape}"
        )

    # if tolerance_mm is None, use the minimum voxel spacing as the tolerance (same rule as Metric.NSD)
    if tolerance_mm is None:
        tolerance_mm = min(voxelspacing) if voxelspacing is not None else 0.5
    if tolerance_mm == 0.5:
        warnings.warn(
            "The tolerance is set to 0.5, which is the default value, which may not be appropriate for your data."
        )
    if voxelspacing is None:
        voxelspacing = (1.0,) * reference.ndim

    if not reference.any() and not prediction.any():
        # DeepMind's implementation returns 0/0 here; return NaN explicitly instead of via a RuntimeWarning
        return float("nan")

    surface_distances = compute_surface_distances(
        reference, prediction, spacing_mm=tuple(float(s) for s in voxelspacing)
    )
    return float(compute_surface_dice_at_tolerance(surface_distances, tolerance_mm))


def _compute_instance_normalized_surface_dice_deepmind(
    ref_labels: np.ndarray,
    pred_labels: np.ndarray,
    ref_instance_idx: int | None = None,
    pred_instance_idx: int | None = None,
    voxelspacing=None,
    tolerance_mm=None,
    *args,
    **kwargs,
):
    """Computes the instance-wise Surface Dice (DeepMind reference implementation) between two instances.

    Args:
        ref_labels (np.ndarray): The reference mask
        pred_labels (np.ndarray): The prediction mask
        ref_instance_idx (int | None, optional): The reference instance index. Defaults to None.
        pred_instance_idx (int | None, optional): The prediction instance index. Defaults to None.
        voxelspacing (tuple[float, ...] | None, optional): The voxel spacing per axis, in the same axis order as the arrays. Defaults to None.
        tolerance_mm (float | None, optional): The tolerance in real world coordinates. If None, the minimum voxel spacing is used. If voxelspacing is None, the tolerance is set to 0.5. Defaults to None.

    Returns:
        float: Surface Dice (DeepMind)
    """
    if ref_instance_idx is None and pred_instance_idx is None:
        return _compute_normalized_surface_dice_deepmind(
            reference=ref_labels,
            prediction=pred_labels,
            voxelspacing=voxelspacing,
            tolerance_mm=tolerance_mm,
        )
    ref_instance_mask = ref_labels == ref_instance_idx
    pred_instance_mask = pred_labels == pred_instance_idx
    return _compute_normalized_surface_dice_deepmind(
        reference=ref_instance_mask,
        prediction=pred_instance_mask,
        voxelspacing=voxelspacing,
        tolerance_mm=tolerance_mm,
    )
