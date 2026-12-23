"""Algorithms for matching predicted instances to reference instances."""

from abc import ABCMeta, abstractmethod
from dataclasses import dataclass, replace

import numpy as np

from panoptica._functionals import (
    _expand_labels,
    _calc_matching_metric_of_overlapping_labels,
    _calc_matching_metric_of_overlapping_partlabels,
    _get_orig_onehotcc_structure,
    _map_labels,
)
from panoptica.metrics import Metric
from panoptica.utils.processing_pair import (
    MatchedInstancePair,
    UnmatchedInstancePair,
)
from panoptica.utils.instancelabelmap import InstanceLabelMap
from panoptica.utils.config import SupportsConfig
from panoptica.utils.label_group import LabelGroup, LabelPartGroup


@dataclass
class MatchingContext:
    """Encapsulates context information needed for matching operations."""

    label_group: LabelGroup | None = None
    n_ref_labels: int | None = None
    processing_pair_orig_shape: tuple | None = None
    voxelspacing: tuple[float, ...] | None = None

    @property
    def is_part_group(self) -> bool:
        """Check if this context represents a part group."""
        return isinstance(self.label_group, LabelPartGroup)


def _spatial_instance_map(
    arr: np.ndarray, context: MatchingContext | None, matching_metric: Metric
):
    """Return the instance map a spatial matching metric can use.

    One-hot data (from OneHotConnectedComponentsInstanceApproximator, which part
    groups always use) arrives flattened to 1-D, with
    ``(n_ref_labels + 1) * prod(processing_pair_orig_shape)`` elements. For spatial
    metrics, such an array is reshaped to ``(n_ref_labels + 1, *orig_shape)`` and
    reduced to channel 0, the instance map of all foreground, so distances use the
    original voxelspacing. Non-spatial metrics (e.g. IoU, DSC) and all other
    arrays, including real 1-D inputs, are returned unchanged.
    """
    if (
        matching_metric.requires_spatial
        and context is not None
        and arr.ndim == 1
        and context.processing_pair_orig_shape is not None
        and context.n_ref_labels is not None
    ):
        # n_ref_labels may be a NumPy scalar of the input dtype (e.g. uint8), where
        # n_ref_labels + 1 could overflow, so compute with Python ints
        n_ref_labels = int(context.n_ref_labels)
        if arr.size == (n_ref_labels + 1) * int(
            np.prod(context.processing_pair_orig_shape)
        ):
            return _get_orig_onehotcc_structure(
                arr, n_ref_labels, context.processing_pair_orig_shape
            )[0]
    return arr


class InstanceMatchingAlgorithm(SupportsConfig, metaclass=ABCMeta):
    """
    Abstract base class for instance matching algorithms in panoptic segmentation evaluation.

    Methods:
        _match_instances(self, unmatched_instance_pair: UnmatchedInstancePair, context: MatchingContext = None, **kwargs) -> InstanceLabelMap:
            Abstract method to be implemented by subclasses for instance matching.

        match_instances(self, unmatched_instance_pair: UnmatchedInstancePair, **kwargs) -> MatchedInstancePair:
            Perform instance matching on the given UnmatchedInstancePair.

    Example:
    >>> class CustomInstanceMatcher(InstanceMatchingAlgorithm):
    ...     def _match_instances(self, unmatched_instance_pair: UnmatchedInstancePair, context: MatchingContext = None, **kwargs) -> InstanceLabelMap:
    ...         # Implementation of instance matching algorithm
    ...         pass
    ...
    >>> matcher = CustomInstanceMatcher()
    >>> unmatched_instance_pair = UnmatchedInstancePair(...)
    >>> result = matcher.match_instances(unmatched_instance_pair)
    """

    @abstractmethod
    def _match_instances(
        self,
        unmatched_instance_pair: UnmatchedInstancePair,
        context: MatchingContext | None = None,
        **kwargs,
    ) -> InstanceLabelMap:
        """
        Abstract method to be implemented by subclasses for instance matching.

        Args:
            unmatched_instance_pair (UnmatchedInstancePair): The unmatched instance pair to be matched.
            context (Optional[MatchingContext]): Context information for matching. If None, a default context will be created.
            **kwargs: Additional keyword arguments.

        Returns:
            InstanceLabelMap: The result of the instance matching.
        """
        pass

    def match_instances(
        self,
        unmatched_instance_pair: UnmatchedInstancePair,
        label_group=None,
        n_ref_labels=None,
        processing_pair_orig_shape=None,
        voxelspacing: tuple[float, ...] | None = None,
        **kwargs,
    ) -> MatchedInstancePair:
        """
        Perform instance matching on the given UnmatchedInstancePair.

        Args:
            unmatched_instance_pair (UnmatchedInstancePair): The unmatched instance pair to be matched.
            label_group: The label group object for this group.
            n_ref_labels: Number of reference labels.
            processing_pair_orig_shape: Original shape of the processing pair.
            voxelspacing: Voxel spacing per axis, used by spatial matching metrics (e.g. ASSD, HD95, NSD). If None, no spacing is passed to the metric: distances are then in voxels, and NSD falls back to its 0.5 tolerance instead of the smallest spacing.
            **kwargs: Additional keyword arguments.

        Returns:
            MatchedInstancePair: The result of the instance matching.
        """
        # Create context only if any context information is provided
        context = None
        if (
            label_group is not None
            or n_ref_labels is not None
            or processing_pair_orig_shape is not None
            or voxelspacing is not None
        ):
            context = MatchingContext(
                label_group=label_group,
                n_ref_labels=n_ref_labels,
                processing_pair_orig_shape=processing_pair_orig_shape,
                voxelspacing=voxelspacing,
            )

        # Matching may score a modified copy (e.g. with expanded instances), but the
        # resulting labelmap is always applied to the original arrays
        scoring_pair, scoring_context = self._scoring_pair(
            unmatched_instance_pair, context
        )
        instance_labelmap = self._match_instances(
            scoring_pair,
            scoring_context,
            **kwargs,
        )

        return map_instance_labels(unmatched_instance_pair, instance_labelmap)

    def _scoring_pair(
        self,
        unmatched_instance_pair: UnmatchedInstancePair,
        context: MatchingContext | None,
    ) -> tuple[UnmatchedInstancePair, MatchingContext | None]:
        """Return the instance pair (and its matching context) that matching scores are computed on.

        The default is the input pair and context themselves. Subclasses may return a
        modified copy; it only affects which instances are matched, not the evaluated
        metrics.
        """
        return unmatched_instance_pair, context

    def _calculate_matching_metric_pairs(
        self,
        unmatched_instance_pair: UnmatchedInstancePair,
        context: MatchingContext | None,
        matching_metric: Metric,
    ) -> list[tuple[float, tuple[int, int]]]:
        """
        Calculate matching metric pairs based on context.

        Args:
            unmatched_instance_pair: The unmatched instance pair.
            context: The matching context. If None, defaults to non-part group behavior.
            matching_metric: The metric to use for matching.

        Returns:
            List of (matching_score, (ref_label, pred_label)) tuples.
        """
        pred_arr, ref_arr = (
            unmatched_instance_pair.prediction_arr,
            unmatched_instance_pair.reference_arr,
        )
        ref_labels = unmatched_instance_pair.ref_labels
        voxelspacing = context.voxelspacing if context is not None else None

        if context is not None and context.is_part_group:
            assert (
                context.processing_pair_orig_shape is not None
                and context.n_ref_labels is not None
            )
            return _calc_matching_metric_of_overlapping_partlabels(
                pred_arr,
                ref_arr,
                context.processing_pair_orig_shape,
                context.n_ref_labels,
                matching_metric=matching_metric,
                voxelspacing=voxelspacing,
            )
        else:
            return _calc_matching_metric_of_overlapping_labels(
                _spatial_instance_map(pred_arr, context, matching_metric),
                _spatial_instance_map(ref_arr, context, matching_metric),
                ref_labels,
                matching_metric=matching_metric,
                voxelspacing=voxelspacing,
            )

    @classmethod
    def _yaml_repr(cls, node) -> dict:
        raise NotImplementedError(
            f"Tried to get yaml representation of abstract class {cls.__name__}"
        )
        return {}


def map_instance_labels(
    processing_pair: UnmatchedInstancePair, labelmap: InstanceLabelMap
) -> MatchedInstancePair:
    """
    Map instance labels based on the provided labelmap and create a MatchedInstancePair.

    Args:
        processing_pair (UnmatchedInstancePair): The unmatched instance pair containing original labels.
        labelmap (InstanceLabelMap): The instance label map obtained from instance matching.

    Returns:
        MatchedInstancePair: The result of mapping instance labels.
    """
    prediction_arr = processing_pair.prediction_arr
    ref_labels = processing_pair.ref_labels
    pred_labels = processing_pair.pred_labels

    label_counter = int(max(ref_labels) + 1)
    pred_labelmap = labelmap.get_one_to_one_dictionary()

    # assign missed instances to next unused labels sequentially
    missed_pred_labels = [p for p in pred_labels if p not in pred_labelmap]
    for p in missed_pred_labels:
        pred_labelmap[p] = label_counter
        label_counter += 1

    if not np.all([i in pred_labelmap for i in pred_labels]):
        raise ValueError("Not all prediction labels were assigned to the label map")

    # Using the labelmap, actually change the labels in the array here
    prediction_arr_relabeled = _map_labels(prediction_arr, pred_labelmap)

    # Build a MatchedInstancePair out of the newly derived data
    matched_instance_pair = MatchedInstancePair(
        prediction_arr=prediction_arr_relabeled,
        reference_arr=processing_pair.reference_arr,
    )
    return matched_instance_pair


class ThresholdBasedMatching(InstanceMatchingAlgorithm):
    """Base class for matchers that rely on a metric and a cutoff threshold.

    All threshold-based matchers accept ``matching_dilation``: if set, reference and
    predicted instances are grown by that distance (in the unit of voxelspacing),
    without overlapping each other, before matching scores are computed. See
    NaiveThresholdMatching for details.
    """

    def __init__(
        self,
        matching_metric: Metric = Metric.IOU,
        matching_threshold: float = 0.5,
        strict_threshold: bool = False,
        matching_dilation: float | None = None,
    ):
        self._matching_metric = matching_metric
        self._matching_threshold = matching_threshold
        self._strict_threshold = strict_threshold
        if matching_dilation is not None and (
            isinstance(matching_dilation, bool)
            or not isinstance(matching_dilation, (int, float, np.integer, np.floating))
            or not np.isfinite(matching_dilation)
            or matching_dilation < 0
        ):
            raise ValueError(
                f"matching_dilation must be None or a finite number >= 0, got {matching_dilation!r}"
            )
        self._matching_dilation = (
            float(matching_dilation) if matching_dilation is not None else None
        )

    def _scoring_pair(
        self,
        unmatched_instance_pair: UnmatchedInstancePair,
        context: MatchingContext | None,
    ) -> tuple[UnmatchedInstancePair, MatchingContext | None]:
        """Expand all instances by ``matching_dilation`` (if set) before scoring.

        Instances grow into the background without overlapping each other, see
        ``_expand_labels``. The distance is in the unit of voxelspacing.
        """
        if not self._matching_dilation:
            return unmatched_instance_pair, context
        # _spatial_instance_map returns a different array exactly for flattened
        # one-hot input, which (like part labels) has no plain spatial label map
        if context is not None and (
            context.is_part_group
            or _spatial_instance_map(
                unmatched_instance_pair.reference_arr, context, Metric.ASSD
            )
            is not unmatched_instance_pair.reference_arr
        ):
            raise ValueError(
                "matching_dilation is not supported for part labels or one-hot input."
            )
        voxelspacing = context.voxelspacing if context is not None else None
        # The arrays may be cropped close to the instances (e.g. crop_at_start), so
        # pad them first: otherwise growth would stop at the array border. Only the
        # labelmap of this pair is used, so its shape may differ from the input.
        # The padding is computed per axis, so a fine axis does not inflate the others.
        ndim = unmatched_instance_pair.reference_arr.ndim
        spacing = voxelspacing if voxelspacing is not None else (1.0,) * ndim
        pad = [
            (n, n)
            for n in (int(np.ceil(self._matching_dilation / sp)) for sp in spacing)
        ]
        scoring_pair = UnmatchedInstancePair(
            prediction_arr=_expand_labels(
                np.pad(unmatched_instance_pair.prediction_arr, pad),
                self._matching_dilation,
                voxelspacing,
            ),
            reference_arr=_expand_labels(
                np.pad(unmatched_instance_pair.reference_arr, pad),
                self._matching_dilation,
                voxelspacing,
            ),
        )
        # The padded arrays have a new shape: record it in the context, so they are
        # never mistaken for flattened one-hot data (see _spatial_instance_map)
        if context is not None:
            context = replace(
                context,
                processing_pair_orig_shape=scoring_pair.reference_arr.shape,
            )
        return scoring_pair, context

    @classmethod
    def _yaml_repr(cls, node) -> dict:
        return {
            "matching_metric": node._matching_metric,
            "matching_threshold": node._matching_threshold,
            "strict_threshold": node._strict_threshold,
            "matching_dilation": node._matching_dilation,
        }

    @abstractmethod
    def _match_instances(  # type: ignore[override]
        self,
        unmatched_instance_pair: UnmatchedInstancePair,
        context: MatchingContext | None = None,
        *,
        matching_threshold: float,
        **kwargs,
    ) -> InstanceLabelMap:
        """
        Abstract method to be implemented by subclasses for instance matching.

        Args:
            unmatched_instance_pair (UnmatchedInstancePair): The unmatched instance pair to be matched.
            context (Optional[MatchingContext]): Context information for matching. If None, a default context will be created.
            matching_threshold (float): The threshold to use for matching instances in this operation.
            **kwargs: Additional keyword arguments.

        Returns:
            InstanceLabelMap: The result of the instance matching.
        """
        pass

    def match_instances(
        self,
        unmatched_instance_pair: UnmatchedInstancePair,
        label_group=None,
        n_ref_labels=None,
        processing_pair_orig_shape=None,
        voxelspacing: tuple[float, ...] | None = None,
        *,
        matching_threshold: float | None = None,
        **kwargs,
    ) -> MatchedInstancePair:
        return super().match_instances(
            unmatched_instance_pair,
            label_group=label_group,
            n_ref_labels=n_ref_labels,
            processing_pair_orig_shape=processing_pair_orig_shape,
            voxelspacing=voxelspacing,
            matching_threshold=(
                matching_threshold
                if matching_threshold is not None
                else self._matching_threshold
            ),
            **kwargs,
        )


class NaiveThresholdMatching(ThresholdBasedMatching):
    """
    Instance matching algorithm that performs threshold-based matching.

    Attributes:
        matching_metric (Metric): The metric used for matching.
        matching_threshold (float): The threshold for matching instances. For distance-based matching metrics (e.g., ASSD, HD, HD95, CEDI), it is a distance in the unit of voxelspacing.
        allow_many_to_one (bool): Whether to allow many-to-one matching.
        matching_dilation (float | None): Distance (in the unit of voxelspacing) by which instances are grown, without overlap, before matching scores are computed; evaluated metrics use the original masks. See __init__. Defaults to None (no dilation).
    """

    def __init__(
        self,
        matching_metric: Metric = Metric.IOU,
        matching_threshold: float = 0.5,
        allow_many_to_one: bool = False,
        strict_threshold: bool = False,
        matching_dilation: float | None = None,
    ) -> None:
        """
        Initialize the NaiveThresholdMatching instance.

        Args:
            matching_metric (Metric): The metric used for matching.
            matching_threshold (float): The threshold for matching instances. For distance-based matching metrics (ASSD, HD, HD95, CEDI), it is a distance in the unit of voxelspacing.
            allow_many_to_one (bool): Whether to allow many-to-one matching.
            strict_threshold (bool): If True, a candidate must strictly beat the
                threshold (``>`` instead of ``>=``), so e.g. ``matching_threshold=0``
                rejects zero-overlap pairs. Defaults to False.
            matching_dilation (float | None): If set, every reference and predicted
                instance is grown by this distance (in the unit of voxelspacing) before
                matching scores are computed. Instances grow into the background
                without overlapping or merging, so nearby but non-overlapping instances
                can be matched; as both sides grow, gaps of up to twice this distance
                are bridged. Only the matching uses the grown instances; all evaluated
                metrics use the original masks. Not supported for part labels or
                one-hot input. Defaults to None (no dilation).
        """
        super().__init__(
            matching_metric, matching_threshold, strict_threshold, matching_dilation
        )
        self._allow_many_to_one = allow_many_to_one

    def _match_instances(  # type: ignore[override]
        self,
        unmatched_instance_pair: UnmatchedInstancePair,
        context: MatchingContext | None = None,
        *,
        matching_threshold: float,
        **kwargs,
    ) -> InstanceLabelMap:
        """
        Perform threshold-based instance matching.

        Args:
            unmatched_instance_pair (UnmatchedInstancePair): The unmatched instance pair to be matched.
            context (Optional[MatchingContext]): The matching context.
            matching_threshold (float): The threshold for matching instances. For distance-based matching metrics (ASSD, HD, HD95, CEDI), it is a distance in the unit of voxelspacing.
            **kwargs: Additional keyword arguments.

        Returns:
            InstanceLabelMap: The result of the instance matching.
        """
        labelmap = InstanceLabelMap()

        mm_pairs = self._calculate_matching_metric_pairs(
            unmatched_instance_pair, context, self._matching_metric
        )

        # Loop through matched instances
        for matching_score, (ref_label, pred_label) in mm_pairs:
            if pred_label in labelmap:
                # skip if prediction label is already matched
                continue
            if (
                labelmap.contains_or(pred_label, ref_label)
                and not self._allow_many_to_one
            ):
                continue

            if self._matching_metric.score_beats_threshold(
                matching_score,
                matching_threshold,
                strict_comparison=self._strict_threshold,
            ):
                # Match found, add entry to labelmap
                labelmap.add_labelmap_entry(pred_label, ref_label)

        return labelmap

    @classmethod
    def _yaml_repr(cls, node) -> dict:
        return {
            "matching_metric": node._matching_metric,
            "matching_threshold": node._matching_threshold,
            "allow_many_to_one": node._allow_many_to_one,
            "strict_threshold": node._strict_threshold,
            "matching_dilation": node._matching_dilation,
        }


class MaxBipartiteMatching(ThresholdBasedMatching):
    """
    Instance matching algorithm that performs optimal one-to-one matching based on maximum bipartite graph matching.

    This implementation maximizes the global matching score between predictions and references.

    Attributes:
        matching_metric (Metric): The metric to be used for matching.
        matching_threshold (float): The threshold for matching instances. For distance-based matching metrics (ASSD, HD, HD95, CEDI), it is a distance in the unit of voxelspacing.
        matching_dilation (float | None): Distance (in the unit of voxelspacing) by which instances are grown, without overlap, before matching scores are computed; evaluated metrics use the original masks. See NaiveThresholdMatching. Defaults to None (no dilation).
    """

    def _match_instances(  # type: ignore[override]
        self,
        unmatched_instance_pair: UnmatchedInstancePair,
        context: MatchingContext | None = None,
        *,
        matching_threshold: float,
        **kwargs,
    ) -> InstanceLabelMap:
        """
        Perform optimal instance matching based on maximum bipartite graph matching.

        Args:
            unmatched_instance_pair (UnmatchedInstancePair): The unmatched instance pair to be matched.
            context (Optional[MatchingContext]): The matching context.
            matching_threshold (float): The threshold for matching instances. For distance-based matching metrics (ASSD, HD, HD95, CEDI), it is a distance in the unit of voxelspacing.
            **kwargs: Additional keyword arguments.

        Returns:
            InstanceLabelMap: The result of the instance matching.
        """
        ref_labels = unmatched_instance_pair.ref_labels
        pred_labels = unmatched_instance_pair.pred_labels
        labelmap = InstanceLabelMap()

        if len(ref_labels) == 0 or len(pred_labels) == 0:
            return labelmap

        mm_pairs = self._calculate_matching_metric_pairs(
            unmatched_instance_pair, context, self._matching_metric
        )

        # Create cost matrix for bipartite matching
        cost_matrix = self._create_cost_matrix(
            ref_labels, pred_labels, mm_pairs, matching_threshold
        )

        # Apply maximum bipartite graph matching
        labelmap = self._solve_bipartite_matching(cost_matrix, ref_labels, pred_labels)

        return labelmap

    def _create_cost_matrix(
        self,
        ref_labels: list[int],
        pred_labels: list[int],
        mm_pairs: list[tuple[float, tuple[int, int]]],
        matching_threshold: float,
    ) -> np.ndarray:
        """Create cost matrix for bipartite matching."""
        # Create label to index mappings
        ref_label_to_index = {label: i for i, label in enumerate(ref_labels)}
        pred_label_to_index = {label: i for i, label in enumerate(pred_labels)}

        # Initialize cost matrix with high default cost
        small_number = 1e-6
        default_cost = 1.0 + small_number
        cost_matrix = np.ones((len(ref_labels), len(pred_labels))) * default_cost

        # Fill in known costs for overlapping instances
        for matching_score, (ref_label, pred_label) in mm_pairs:
            if not self._matching_metric.score_beats_threshold(
                matching_score,
                matching_threshold,
                strict_comparison=self._strict_threshold,
            ):
                continue

            ref_idx = ref_label_to_index[ref_label]
            pred_idx = pred_label_to_index[pred_label]
            cost_matrix[ref_idx, pred_idx] = 1.0 - matching_score

        return cost_matrix

    def _solve_bipartite_matching(
        self, cost_matrix: np.ndarray, ref_labels: list[int], pred_labels: list[int]
    ) -> InstanceLabelMap:
        """Solve the bipartite matching problem and return labelmap."""
        from scipy.optimize import linear_sum_assignment

        row_indices, col_indices = linear_sum_assignment(cost_matrix)
        labelmap = InstanceLabelMap()

        for i, j in zip(row_indices, col_indices):
            if cost_matrix[i, j] < 1.0:  # Valid match
                ref_label = ref_labels[i]
                pred_label = pred_labels[j]
                labelmap.add_labelmap_entry(int(pred_label), int(ref_label))

        return labelmap

    @classmethod
    def _yaml_repr(cls, node) -> dict:
        return {
            "matching_metric": node._matching_metric,
            "matching_threshold": node._matching_threshold,
            "strict_threshold": node._strict_threshold,
            "matching_dilation": node._matching_dilation,
        }


class MaximizeMergeMatching(ThresholdBasedMatching):
    """
    Instance matching algorithm that performs many-to-one matching based on metric. Will merge if combined instance metric is greater than individual one. Only matches if at least a single instance exceeds the threshold.

    Attributes:
        matching_metric (Metric): The metric to be used for matching.
        matching_threshold (float): The threshold for matching instances. For distance-based matching metrics (ASSD, HD, HD95, CEDI), it is a distance in the unit of voxelspacing.
        matching_dilation (float | None): Distance (in the unit of voxelspacing) by which instances are grown, without overlap, before matching scores are computed; evaluated metrics use the original masks. See NaiveThresholdMatching. Defaults to None (no dilation).
    """

    def _match_instances(  # type: ignore[override]
        self,
        unmatched_instance_pair: UnmatchedInstancePair,
        context: MatchingContext | None = None,
        *,
        matching_threshold: float,
        **kwargs,
    ) -> InstanceLabelMap:
        """
        Perform many-to-one instance matching based on metric values.

        Args:
            unmatched_instance_pair (UnmatchedInstancePair): The unmatched instance pair to be matched.
            context (Optional[MatchingContext]): The matching context.
            matching_threshold (float): The threshold for matching instances. For distance-based matching metrics (ASSD, HD, HD95, CEDI), it is a distance in the unit of voxelspacing.
            **kwargs: Additional keyword arguments.

        Returns:
            InstanceLabelMap: The result of the instance matching.
        """
        ref_labels = unmatched_instance_pair.ref_labels
        # pred_labels = unmatched_instance_pair._pred_labels

        # Initialize variables for True Positives (tp) and False Positives (fp)
        labelmap = InstanceLabelMap()
        score_ref: dict[int, float] = {}

        pred_arr, ref_arr = (
            _spatial_instance_map(
                unmatched_instance_pair.prediction_arr, context, self._matching_metric
            ),
            _spatial_instance_map(
                unmatched_instance_pair.reference_arr, context, self._matching_metric
            ),
        )
        voxelspacing = context.voxelspacing if context is not None else None
        mm_pairs = _calc_matching_metric_of_overlapping_labels(
            prediction_arr=pred_arr,
            reference_arr=ref_arr,
            ref_labels=ref_labels,
            matching_metric=self._matching_metric,
            voxelspacing=voxelspacing,
        )

        # Loop through matched instances to compute PQ components
        for matching_score, (ref_label, pred_label) in mm_pairs:
            if labelmap.contains_pred(pred_label=pred_label):
                # skip if prediction label is already matched
                continue
            if labelmap.contains_ref(ref_label):
                pred_labels_ = labelmap.get_pred_labels_matched_to_ref(ref_label)
                new_score = self.new_combination_score(
                    pred_labels_,
                    pred_label,
                    ref_label,
                    unmatched_instance_pair,
                    voxelspacing=voxelspacing,
                    context=context,
                )
                if new_score > score_ref[ref_label]:
                    labelmap.add_labelmap_entry(pred_label, ref_label)
                    score_ref[ref_label] = new_score
            elif self._matching_metric.score_beats_threshold(
                matching_score,
                matching_threshold,
                strict_comparison=self._strict_threshold,
            ):
                # Match found, increment true positive count and collect IoU and Dice values
                labelmap.add_labelmap_entry(pred_label, ref_label)
                score_ref[ref_label] = matching_score
                # map label ref_idx to pred_idx
        return labelmap

    def new_combination_score(
        self,
        pred_labels: list[int],
        new_pred_label: int,
        ref_label: int,
        unmatched_instance_pair: UnmatchedInstancePair,
        voxelspacing: tuple[float, ...] | None = None,
        context: MatchingContext | None = None,
    ):
        pred_labels.append(new_pred_label)
        score = self._matching_metric(
            _spatial_instance_map(
                unmatched_instance_pair.reference_arr, context, self._matching_metric
            ),
            prediction_arr=_spatial_instance_map(
                unmatched_instance_pair.prediction_arr, context, self._matching_metric
            ),
            ref_instance_idx=ref_label,
            pred_instance_idx=pred_labels,
            voxelspacing=voxelspacing,
        )
        return score

    @classmethod
    def _yaml_repr(cls, node) -> dict:
        return {
            "matching_metric": node._matching_metric,
            "matching_threshold": node._matching_threshold,
            "strict_threshold": node._strict_threshold,
            "matching_dilation": node._matching_dilation,
        }
