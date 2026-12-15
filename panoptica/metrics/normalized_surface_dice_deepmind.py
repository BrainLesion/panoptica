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
    threshold=None,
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
        threshold (float | None, optional): The tolerance for the surface distance in real world coordinates (the unit of voxelspacing). This is DeepMind's `tolerance_mm`; it is named `threshold` here for consistency with Metric.NSD. If None, the minimum voxel spacing is used, as in Metric.NSD. If voxelspacing is None, the threshold is set to 0.5. Within Panoptica_Evaluator a voxel spacing is always passed (unit spacing if none is given), so the default there is the smallest spacing (1.0 for unit spacing). Defaults to None.

    Returns:
        float: The surface dice in [0, 1]. NaN if both masks are empty.

    Raises:
        ValueError: If reference and prediction have different shapes.
    """
    reference = np.asarray(reference).astype(bool)
    prediction = np.asarray(prediction).astype(bool)
    if reference.shape != prediction.shape:
        # DeepMind's implementation would broadcast compatible shapes silently
        raise ValueError(
            f"NSD_DM requires reference and prediction of the same shape, got {reference.shape} and {prediction.shape}"
        )

    # if threshold is None, use the minimum voxel spacing as the threshold (same rule as Metric.NSD)
    if threshold is None:
        if voxelspacing is not None:
            threshold = min(voxelspacing)
        else:
            # Warn only for this fallback, not for an explicit or spacing-derived 0.5
            threshold = 0.5
            warnings.warn(
                "The threshold is set to 0.5, which is the default value, which may not be appropriate for your data."
            )
    if voxelspacing is None:
        voxelspacing = (1.0,) * reference.ndim

    if not reference.any() and not prediction.any():
        # DeepMind's implementation returns 0/0 here; return NaN explicitly instead of via a RuntimeWarning
        return float("nan")

    surface_distances = compute_surface_distances(
        reference, prediction, spacing_mm=tuple(float(s) for s in voxelspacing)
    )
    # panoptica's `threshold` is DeepMind's `tolerance_mm`
    return float(
        compute_surface_dice_at_tolerance(surface_distances, tolerance_mm=threshold)
    )


def _compute_instance_normalized_surface_dice_deepmind(
    ref_labels: np.ndarray,
    pred_labels: np.ndarray,
    ref_instance_idx: int | None = None,
    pred_instance_idx: int | None = None,
    voxelspacing=None,
    threshold=None,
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
        threshold (float | None, optional): The tolerance for the surface distance in real world coordinates (DeepMind's `tolerance_mm`). If None, the minimum voxel spacing is used. If voxelspacing is None, the threshold is set to 0.5. Defaults to None.

    Returns:
        float: Surface Dice (DeepMind)
    """
    if ref_instance_idx is None and pred_instance_idx is None:
        return _compute_normalized_surface_dice_deepmind(
            reference=ref_labels,
            prediction=pred_labels,
            voxelspacing=voxelspacing,
            threshold=threshold,
        )
    ref_instance_mask = ref_labels == ref_instance_idx
    pred_instance_mask = pred_labels == pred_instance_idx
    return _compute_normalized_surface_dice_deepmind(
        reference=ref_instance_mask,
        prediction=pred_instance_mask,
        voxelspacing=voxelspacing,
        threshold=threshold,
    )
