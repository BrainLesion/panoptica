# Call 'python -m unittest' on this folder
# coverage run -m unittest
# coverage report
# coverage html
import unittest
import numpy as np
import warnings
import sys
from pathlib import Path

import unittest
import numpy as np

from panoptica.utils.citation_reminder import disable_citation_reminder
from panoptica.instance_approximator import InstanceApproximator
from panoptica.instance_matcher import InstanceMatchingAlgorithm
from panoptica.panoptica_evaluator import Panoptica_Evaluator
from panoptica.panoptica_result import PanopticaResult
from panoptica.utils.edge_case_handling import (
    EdgeCaseHandler,
)

# Suppress SWIG-related deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*SwigPy.*")
warnings.filterwarnings(
    "ignore", category=DeprecationWarning, message=".*swigvarlink.*"
)

from panoptica import Panoptica_Evaluator, InputType
from panoptica.utils.segmentation_class import SegmentationClassGroups
from panoptica.instance_approximator import (
    ConnectedComponentsInstanceApproximator,
    OneHotConnectedComponentsInstanceApproximator,
)
from panoptica.instance_matcher import (
    NaiveThresholdMatching,
    MaxBipartiteMatching,
    MaximizeMergeMatching,
    MatchingContext,
    _spatial_instance_map,
)
from panoptica.metrics import Metric
from panoptica.utils.processing_pair import UnmatchedInstancePair
from panoptica.utils.label_group import LabelGroup, LabelPartGroup
from panoptica._functionals import _expand_labels
from unit_tests.unit_test_utils import (
    case_simple_identical,
    case_simple_nooverlap,
    case_simple_shifted,
    case_simple_overpredicted,
    case_simple_underpredicted,
    case_simple_overlap_but_large_discrepancy,
    case_multiple_overlapping_instances,
)


class BaseMatcherTest(unittest.TestCase):
    """Base class for matcher tests with common functionality."""

    def setUp(self) -> None:
        disable_citation_reminder()
        return super().setUp()

    def create_evaluator(self, matcher, groups):
        """Create a Panoptica evaluator with given matcher and groups."""
        class_groups = SegmentationClassGroups(groups)
        return Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=matcher,
            segmentation_class_groups=class_groups,
        )

    def create_masks(self, size=(28, 28)):
        """Create empty prediction and reference masks."""
        return np.zeros(size, dtype=np.int32), np.zeros(size, dtype=np.int32)

    def assert_metrics_match(
        self, actual_results, expected_results, class_name="class_1"
    ):
        """Assert that all important metrics match expected values."""
        class_result = actual_results[class_name].to_dict()
        important_metrics = [
            "tp",
            "fp",
            "fn",
            "sq",
            "rq",
            "pq",
            "sq_dsc",
            "global_bin_dsc",
        ]

        for metric in important_metrics:
            with self.subTest(metric=metric):
                actual_value = class_result[metric]
                expected_value = expected_results[metric]

                if isinstance(actual_value, float):
                    self.assertAlmostEqual(
                        actual_value,
                        expected_value,
                        places=4,
                        msg=f"Metric {metric}: expected {expected_value}, got {actual_value}",
                    )
                else:
                    self.assertEqual(
                        actual_value,
                        expected_value,
                        msg=f"Metric {metric}: expected {expected_value}, got {actual_value}",
                    )

    def run_overlap_scenario(
        self,
        matcher,
        pred_setup_func,
        ref_setup_func,
        expected_results=None,
        groups=None,
        class_name="class_1",
    ):
        """Generic helper method for different overlap scenarios."""
        if groups is None:
            groups = {"class_1": (1, False)}

        evaluator = self.create_evaluator(matcher, groups)
        pred_masks, ref_masks = self.create_masks()

        # Apply setup functions to create the specific test scenario
        pred_setup_func(pred_masks)
        ref_setup_func(ref_masks)

        # Run evaluation and assert results
        results = evaluator.evaluate(pred_masks, ref_masks, verbose=False)
        if expected_results is not None:
            self.assert_metrics_match(results, expected_results, class_name)
        return results


class Test_Naive_Matcher_Variations(BaseMatcherTest):
    def test_perfect_overlap_masks(self):
        """Test case with perfect overlap between prediction and reference masks."""

        def setup_perfect_overlap(masks):
            masks[1:28, 1:28] = 1

        expected_results = {
            "tp": 1,
            "fp": 0,
            "fn": 0,
            "sq": 1.0,
            "rq": 1.0,
            "pq": 1.0,
            "sq_dsc": 1.0,
            "global_bin_dsc": 1.0,
        }

        self.run_overlap_scenario(
            NaiveThresholdMatching(matching_threshold=0.0),
            setup_perfect_overlap,
            setup_perfect_overlap,
            expected_results,
        )

    def test_no_overlap_masks(self):
        """Test case with no overlap between prediction and reference masks."""

        def setup_pred_no_overlap(masks):
            masks[1:14, 1:14] = 1

        def setup_ref_no_overlap(masks):
            masks[15:28, 15:28] = 1

        expected_results = {
            "tp": 0,
            "fp": 1,
            "fn": 1,
            "sq": 0.0,
            "rq": 0.0,
            "pq": 0.0,
            "sq_dsc": 0.0,
            "global_bin_dsc": 0.0,
        }

        self.run_overlap_scenario(
            NaiveThresholdMatching(matching_threshold=0.0),
            setup_pred_no_overlap,
            setup_ref_no_overlap,
            expected_results,
        )

    def test_score_beats_threshold_strict_flag(self):
        """The strict flag flips the boundary comparison from >=/<= to >/<."""
        from panoptica.metrics import Metric

        # increasing metric (IOU): a score equal to the threshold passes only non-strict
        self.assertTrue(Metric.IOU.score_beats_threshold(0.5, 0.5))
        self.assertFalse(
            Metric.IOU.score_beats_threshold(0.5, 0.5, strict_comparison=True)
        )
        self.assertTrue(
            Metric.IOU.score_beats_threshold(0.6, 0.5, strict_comparison=True)
        )
        # decreasing metric (ASSD): a distance equal to the threshold likewise
        self.assertTrue(Metric.ASSD.score_beats_threshold(0.5, 0.5))
        self.assertFalse(
            Metric.ASSD.score_beats_threshold(0.5, 0.5, strict_comparison=True)
        )
        self.assertTrue(
            Metric.ASSD.score_beats_threshold(0.4, 0.5, strict_comparison=True)
        )

    def test_strict_threshold_rejects_score_equal_to_threshold(self):
        """A pair whose IOU exactly equals the threshold matches with >= but not >."""

        # ref: 4x5 = 20 voxels; pred: 2x5 = 10 voxels fully inside ref -> IOU = 0.5
        def setup_ref(masks):
            masks[2:6, 2:7] = 1

        def setup_pred(masks):
            masks[2:4, 2:7] = 1

        # non-strict: 0.5 >= 0.5 -> matched (TP)
        self.run_overlap_scenario(
            NaiveThresholdMatching(matching_threshold=0.5),
            setup_pred,
            setup_ref,
            {
                "tp": 1,
                "fp": 0,
                "fn": 0,
                "sq": 0.5,
                "rq": 1.0,
                "pq": 0.5,
                "sq_dsc": 2 / 3,
                "global_bin_dsc": 2 / 3,
            },
        )

        # strict: 0.5 > 0.5 is False -> no instance match (FP + FN); the global binary
        # overlap metric is independent of instance matching and stays the same
        self.run_overlap_scenario(
            NaiveThresholdMatching(matching_threshold=0.5, strict_threshold=True),
            setup_pred,
            setup_ref,
            {
                "tp": 0,
                "fp": 1,
                "fn": 1,
                "sq": 0.0,
                "rq": 0.0,
                "pq": 0.0,
                "sq_dsc": 0.0,
                "global_bin_dsc": 2 / 3,
            },
        )

    def test_strict_threshold_equal_with_threshold_zero(self):
        """A pair whose IOU exactly equals the threshold matches with >= but not >."""

        # non-strict evaluator
        pe_normal = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(
                matching_threshold=0.0, strict_threshold=False
            ),
        )
        # strict evaluator
        pe_strict = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(
                matching_threshold=0.0, strict_threshold=True
            ),
        )

        for case in (
            case_simple_identical,
            case_simple_nooverlap,
            case_simple_shifted,
            case_simple_overpredicted,
            case_simple_underpredicted,
            case_simple_overlap_but_large_discrepancy,
            case_multiple_overlapping_instances,
        ):
            # not strict
            pred_masks, ref_masks = case()
            result_normal = pe_normal.evaluate(pred_masks, ref_masks, verbose=False)
            # strict
            pred_masks, ref_masks = case()
            result_strict = pe_strict.evaluate(pred_masks, ref_masks, verbose=False)

            # Compare the results
            for class_name in result_normal.keys():
                with self.subTest(case=case.__name__, class_name=class_name):
                    normal_metrics = result_normal[class_name].to_dict()
                    strict_metrics = result_strict[class_name].to_dict()

                    # Check that the metrics are equal for both evaluators
                    for metric in normal_metrics.keys():
                        # check that they are equal or both nan
                        if not np.isfinite(normal_metrics[metric]) and not np.isfinite(
                            strict_metrics[metric]
                        ):
                            continue
                        self.assertEqual(
                            normal_metrics[metric],
                            strict_metrics[metric],
                            f"Metric {metric} differs between normal and strict evaluators for case {case.__name__} and class {class_name}",
                        )


class Test_Bipartite_Matcher_Variations(BaseMatcherTest):
    def test_perfect_overlap_masks(self):
        """Test case with perfect overlap between prediction and reference masks."""

        def setup_perfect_overlap(masks):
            masks[1:28, 1:28] = 1

        expected_results = {
            "tp": 1,
            "fp": 0,
            "fn": 0,
            "sq": 1.0,
            "rq": 1.0,
            "pq": 1.0,
            "sq_dsc": 1.0,
            "global_bin_dsc": 1.0,
        }

        self.run_overlap_scenario(
            MaxBipartiteMatching(matching_threshold=0.0),
            setup_perfect_overlap,
            setup_perfect_overlap,
            expected_results,
        )

    def test_no_overlap_masks(self):
        """Test case with no overlap between prediction and reference masks."""

        def setup_pred_no_overlap(masks):
            masks[1:14, 1:14] = 1

        def setup_ref_no_overlap(masks):
            masks[15:28, 15:28] = 1

        expected_results = {
            "tp": 0,
            "fp": 1,
            "fn": 1,
            "sq": 0.0,
            "rq": 0.0,
            "pq": 0.0,
            "sq_dsc": 0.0,
            "global_bin_dsc": 0.0,
        }

        # Note: Original code used NaiveThresholdMatching here, which seems like a bug
        # Changed to MaxBipartiteMatching to match the class name
        self.run_overlap_scenario(
            MaxBipartiteMatching(matching_threshold=0.0),
            setup_pred_no_overlap,
            setup_ref_no_overlap,
            expected_results,
        )


class Test_Part_Matcher_Variations(BaseMatcherTest):
    def get_part_groups(self):
        """Get the complex groups configuration for part tests."""
        return {
            "class_1": (1, False),
            "class_2": (2, False),
            "class_3": (3, False),
            "class_4": (4, True),
            "Part": LabelPartGroup([1], [2], False),
        }

    def test_perfect_overlap_masks(self):
        """Test case with perfect overlap between prediction and reference masks."""

        def setup_perfect(masks):
            # Stuff Classes first (lowest hierarchy)
            masks[1:30, 1:30] = 4
            # Thing Classes next (medium hierarchy)
            masks[7:20, 7:20] = 1
            masks[22:27, 22:27] = 3
            # Part Classes last (highest hierarchy)
            masks[14:19, 14:19] = 2

        expected_results = {
            "tp": 1,
            "fp": 0,
            "fn": 0,
            "sq": 1.0,
            "rq": 1.0,
            "pq": 1.0,
            "sq_dsc": 1.0,
            "global_bin_dsc": 1.0,
        }

        self.run_overlap_scenario(
            MaxBipartiteMatching(),
            setup_perfect,
            setup_perfect,
            expected_results,
            self.get_part_groups(),
            "part",
        )

    def test_partial_overlap_masks(self):
        """Test case with partial overlap between prediction and reference masks."""

        def setup_pred_partial(masks):
            # Stuff Classes first (lowest hierarchy)
            masks[1:30, 1:30] = 4
            # Thing Classes next (medium hierarchy)
            masks[7:20, 7:20] = 1
            masks[22:27, 22:27] = 3
            # Part Classes last (highest hierarchy)
            masks[14:19, 14:19] = 2

        def setup_ref_partial(masks):
            # Stuff Classes first (lowest hierarchy)
            masks[1:30, 1:30] = 4
            # Thing Classes next (medium hierarchy)
            masks[7:20, 7:20] = 1
            masks[22:27, 22:27] = 3
            # Part Classes last (highest hierarchy) - smaller area
            masks[14:15, 14:19] = 2

        expected_results = {
            "tp": 1,
            "fp": 0,
            "fn": 0,
            "sq": 0.8883,
            "rq": 1.0,
            "pq": 0.8883,
            "sq_dsc": 0.9408,
            "global_bin_dsc": 0.6667,
        }

        self.run_overlap_scenario(
            MaxBipartiteMatching(matching_threshold=0.0),
            setup_pred_partial,
            setup_ref_partial,
            expected_results,
            self.get_part_groups(),
            "part",
        )

    def test_isolation_masks(self):
        """Test case with isolation - multiple part instances in prediction, single in reference."""

        def setup_pred_isolation(masks):
            # Stuff Classes first (lowest hierarchy)
            masks[1:30, 1:30] = 4
            # Thing Classes next (medium hierarchy)
            masks[7:20, 7:20] = 1
            masks[22:27, 22:27] = 3
            # Part Classes last (highest hierarchy) - multiple instances
            masks[8:13, 8:13] = 2
            masks[14:19, 14:19] = 2
            masks[10:15, 22:25] = 2

        def setup_ref_isolation(masks):
            # Stuff Classes first (lowest hierarchy)
            masks[1:30, 1:30] = 4
            # Thing Classes next (medium hierarchy)
            masks[7:20, 7:20] = 1
            masks[22:27, 22:27] = 3
            # Part Classes last (highest hierarchy) - single instance
            masks[14:19, 14:19] = 2

        expected_results = {
            "tp": 1,
            "fp": 1,
            "fn": 0,
            "sq": 0.7934,
            "rq": 0.6667,
            "pq": 0.5289,
            "sq_dsc": 0.8848,
            "global_bin_dsc": 0.7565,
        }

        self.run_overlap_scenario(
            MaxBipartiteMatching(matching_threshold=0.0),
            setup_pred_isolation,
            setup_ref_isolation,
            expected_results,
            self.get_part_groups(),
            "part",
        )

    def test_uneven_pairs_masks(self):
        """Test case with uneven pairs - unequal numbers of thing class instances between prediction and reference."""

        def setup_pred_uneven(masks):
            # Stuff Classes first (lowest hirearchy)
            masks[1:30, 1:30] = 4

            # Thing Classes next (medium hirearchy)
            masks[1:4, 1:4] = 1
            masks[7:20, 7:20] = 1
            masks[22:27, 22:27] = 3

            # Part Classes last (highest hirearchy)
            masks[8:13, 8:13] = 2
            masks[14:19, 14:19] = 2

        def setup_ref_uneven(masks):
            masks[1:30, 1:30] = 4

            # Thing Classes next
            masks[1:3, 1:3] = 1
            masks[7:20, 7:20] = 1
            masks[22:27, 22:27] = 3

            # Part Classes last
            masks[14:19, 14:19] = 2

        expected_results = {
            "tp": 2,
            "fp": 0,
            "fn": 0,
            "sq": 0.4849,
            "rq": 1.0,
            "pq": 0.4849,
            "sq_dsc": 0.5653,
            "global_bin_dsc": 0.8262,
        }

        self.run_overlap_scenario(
            MaxBipartiteMatching(matching_threshold=0.0),
            setup_pred_uneven,
            setup_ref_uneven,
            expected_results,
            self.get_part_groups(),
            "part",
        )

    def test_uneven_class_masks(self):
        """Test case with uneven class - part instances in prediction but none in reference."""

        def setup_pred_uneven_class(masks):
            # Stuff Classes first (lowest hierarchy)
            masks[1:30, 1:30] = 4
            # Thing Classes next (medium hierarchy)
            masks[1:4, 1:4] = 1
            masks[7:20, 7:20] = 1
            masks[22:27, 22:27] = 3
            # Part Classes last (highest hierarchy) - multiple instances
            masks[8:13, 8:13] = 2
            masks[14:19, 14:19] = 2
            masks[10:15, 22:25] = 2

        def setup_ref_uneven_class(masks):
            # Stuff Classes first (lowest hierarchy)
            masks[1:30, 1:30] = 4
            # Thing Classes next (medium hierarchy)
            masks[1:3, 1:3] = 1
            masks[7:20, 7:20] = 1
            masks[22:27, 22:27] = 3
            # Part Classes last (highest hierarchy) - no instances
            # ref_masks[14:19, 14:19] = 2  # commented out - no parts in reference

        expected_results = {
            "tp": 2,
            "fp": 1,
            "fn": 0,
            "sq": 0.501,
            "rq": 0.8,
            "pq": 0.4008,
            "sq_dsc": 0.6062,
            "global_bin_dsc": 0.4727,
        }

        self.run_overlap_scenario(
            MaxBipartiteMatching(matching_threshold=0.0),
            setup_pred_uneven_class,
            setup_ref_uneven_class,
            expected_results,
            self.get_part_groups(),
            "part",
        )


class Test_MultiPart_Matcher_Variations(BaseMatcherTest):
    def get_part_groups(self):
        """Get the complex groups configuration for part tests."""
        return {
            "class_1": (1, False),
            "class_2": (2, False),
            "extra": (5, False),  # Extra class for multi-part tests
            "class_3": (3, False),
            "class_4": (4, True),
            "Part": LabelPartGroup([1], [2, 5], False),
        }

    def test_perfect_overlap_masks(self):
        """Test case with perfect overlap between prediction and reference masks."""

        def setup_perfect_overlap(masks):
            # Stuff Classes first (lowest hierarchy)
            masks[1:30, 1:30] = 4
            # Thing Classes next (medium hierarchy)
            masks[7:20, 7:20] = 1
            masks[22:27, 22:27] = 3
            # Part Classes last (highest hierarchy)
            masks[8:13, 8:10] = 2
            masks[14:19, 14:18] = 5

        expected_results = {
            "tp": 1,
            "fp": 0,
            "fn": 0,
            "sq": 1.0,
            "rq": 1.0,
            "pq": 1.0,
            "sq_dsc": 1.0,
            "global_bin_dsc": 1.0,
        }

        self.run_overlap_scenario(
            MaxBipartiteMatching(matching_threshold=0.0),
            setup_perfect_overlap,
            setup_perfect_overlap,
            expected_results,
            self.get_part_groups(),
            "part",
        )

    def test_partial_overlap_masks(self):
        """Test case with partial overlap between prediction and reference masks."""

        def setup_pred_partial(masks):
            # Stuff Classes first (lowest hierarchy)
            masks[1:30, 1:30] = 4
            # Thing Classes next (medium hierarchy)
            masks[7:20, 7:20] = 1
            masks[22:27, 22:27] = 3
            # Part Classes last (highest hierarchy)
            masks[8:13, 8:11] = 2
            masks[14:19, 14:18] = 5

        def setup_ref_partial(masks):
            # Stuff Classes first (lowest hierarchy)
            masks[1:30, 1:30] = 4
            # Thing Classes next (medium hierarchy)
            masks[7:20, 7:20] = 1
            masks[22:27, 22:27] = 3
            # Part Classes last (highest hierarchy)
            masks[8:13, 8:10] = 2
            masks[14:19, 14:19] = 5

        expected_results = {
            "tp": 1,
            "fp": 0,
            "fn": 0,
            "sq": 0.9425,
            "rq": 1.0,
            "pq": 0.9425,
            "sq_dsc": 0.9704,
            "global_bin_dsc": 0.8963,
        }

        self.run_overlap_scenario(
            MaxBipartiteMatching(matching_threshold=0.0),
            setup_pred_partial,
            setup_ref_partial,
            expected_results,
            self.get_part_groups(),
            "part",
        )

    def test_uneven_classes_masks(self):
        """Test case with uneven classes - different part class types between prediction and reference."""

        def setup_pred_uneven_classes(masks):
            # Stuff Classes first (lowest hierarchy)
            masks[1:30, 1:30] = 4
            # Thing Classes next (medium hierarchy)
            masks[7:20, 7:20] = 1
            masks[22:27, 22:27] = 3
            # Part Classes last (highest hierarchy)
            masks[8:13, 8:11] = 2
            masks[14:19, 14:18] = 5

        def setup_ref_uneven_classes(masks):
            # Stuff Classes first (lowest hierarchy)
            masks[1:30, 1:30] = 4
            # Thing Classes next (medium hierarchy)
            masks[7:20, 7:20] = 1
            masks[22:27, 22:27] = 3
            # Part Classes last (highest hierarchy) - only class 5, no class 2
            masks[14:19, 14:19] = 5

        expected_results = {
            "tp": 1,
            "fp": 0,
            "fn": 0,
            "sq": 0.8883,
            "rq": 1.0,
            "pq": 0.8883,
            "sq_dsc": 0.9408,
            "global_bin_dsc": 0.6296,
        }

        self.run_overlap_scenario(
            MaxBipartiteMatching(matching_threshold=0.0),
            setup_pred_uneven_classes,
            setup_ref_uneven_classes,
            expected_results,
            self.get_part_groups(),
            "part",
        )

    def test_no_parts_masks(self):
        """Test case with no part classes - only thing classes present."""

        def setup_pred_no_parts(masks):
            # Stuff Classes first (lowest hierarchy)
            masks[1:30, 1:30] = 4
            # Thing Classes next (medium hierarchy) - different size than reference
            masks[7:20, 7:10] = 1
            masks[22:27, 22:27] = 3
            # Part Classes last (highest hierarchy) - none present

        def setup_ref_no_parts(masks):
            # Stuff Classes first (lowest hierarchy)
            masks[1:30, 1:30] = 4
            # Thing Classes next (medium hierarchy)
            masks[7:20, 7:20] = 1
            masks[22:27, 22:27] = 3
            # Part Classes last (highest hierarchy) - none present

        expected_results = {
            "tp": 1,
            "fp": 0,
            "fn": 0,
            "sq": 0.2308,
            "rq": 1.0,
            "pq": 0.2308,
            "sq_dsc": 0.375,
            "global_bin_dsc": 0.375,
        }

        self.run_overlap_scenario(
            MaxBipartiteMatching(matching_threshold=0.0),
            setup_pred_no_parts,
            setup_ref_no_parts,
            expected_results,
            self.get_part_groups(),
            "part",
        )


class Test_Matcher_Voxelspacing(unittest.TestCase):
    """Spatial matching metrics must use the voxel spacing, like the evaluated metrics."""

    def setUp(self) -> None:
        disable_citation_reminder()
        return super().setUp()

    def test_spatial_matching_metric_uses_voxelspacing(self):
        ref = np.zeros((40, 40), np.uint16)
        pred = ref.copy()
        ref[10:30, 10:20] = 1
        pred[12:32, 10:20] = 1  # shifted 2 voxels along the first axis
        # ASSD is 0.64 in voxel units, but 1.54 with spacing (3.0, 1.0)
        for matcher_cls in (
            NaiveThresholdMatching,
            MaxBipartiteMatching,
            MaximizeMergeMatching,
        ):
            with self.subTest(matcher=matcher_cls.__name__):
                evaluator = Panoptica_Evaluator(
                    expected_input=InputType.UNMATCHED_INSTANCE,
                    instance_matcher=matcher_cls(
                        matching_metric=Metric.ASSD, matching_threshold=1.0
                    ),
                    instance_metrics=[Metric.ASSD],
                )
                unit = evaluator.evaluate(pred, ref, voxelspacing=(1.0, 1.0))
                aniso = evaluator.evaluate(pred, ref, voxelspacing=(3.0, 1.0))
                self.assertEqual(unit["ungrouped"].tp, 1)
                self.assertEqual(aniso["ungrouped"].tp, 0)

    def test_merge_score_uses_voxelspacing(self):
        ref = np.zeros((40, 40), np.uint16)
        pred = ref.copy()
        ref[5:35, 10:20] = 1
        pred[5:20, 10:20] = 1
        pred[20:35, 10:22] = 2
        voxelspacing = (1.0, 4.0)
        matcher = MaximizeMergeMatching(matching_metric=Metric.ASSD)

        score = matcher.new_combination_score(
            [1],
            2,
            1,
            UnmatchedInstancePair(prediction_arr=pred, reference_arr=ref),
            voxelspacing=voxelspacing,
        )
        expected = Metric.ASSD(
            reference_arr=ref,
            prediction_arr=(pred > 0).astype(np.uint16),
            voxelspacing=voxelspacing,
        )
        self.assertAlmostEqual(score, expected)

    def test_part_matching_uses_voxelspacing(self):
        ref = np.zeros((40, 40), np.int32)
        pred = ref.copy()
        ref[10:30, 10:20] = 1
        ref[14:20, 12:18] = 2
        pred[12:32, 10:20] = 1
        pred[16:22, 12:18] = 2
        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(
                matching_metric=Metric.ASSD, matching_threshold=1.0
            ),
            segmentation_class_groups=SegmentationClassGroups(
                {"Part": LabelPartGroup([1], [2], False)}
            ),
            instance_metrics=[Metric.DSC],
        )
        unit = evaluator.evaluate(pred, ref, voxelspacing=(1.0, 1.0))
        aniso = evaluator.evaluate(pred, ref, voxelspacing=(3.0, 1.0))
        self.assertEqual(unit["part"].tp, 1)
        self.assertEqual(aniso["part"].tp, 0)

    def test_onehot_matching_uses_voxelspacing(self):
        # Flattened one-hot arrays must be scored in their original shape
        ref = np.zeros((40, 40), np.uint16)
        pred = ref.copy()
        ref[10:30, 10:20] = 1
        pred[12:32, 10:20] = 1  # shifted 2 voxels along the first axis
        for matcher_cls in (
            NaiveThresholdMatching,
            MaxBipartiteMatching,
            MaximizeMergeMatching,
        ):
            with self.subTest(matcher=matcher_cls.__name__):
                evaluator = Panoptica_Evaluator(
                    expected_input=InputType.SEMANTIC,
                    instance_approximator=OneHotConnectedComponentsInstanceApproximator(),
                    instance_matcher=matcher_cls(
                        matching_metric=Metric.ASSD, matching_threshold=1.0
                    ),
                    instance_metrics=[Metric.DSC],
                )
                unit = evaluator.evaluate(pred, ref, voxelspacing=(1.0, 1.0))
                aniso = evaluator.evaluate(pred, ref, voxelspacing=(3.0, 1.0))
                self.assertEqual(unit["ungrouped"].tp, 1)
                self.assertEqual(aniso["ungrouped"].tp, 0)

    def test_merge_part_matching_uses_voxelspacing(self):
        # MaximizeMergeMatching scores part groups on the flattened one-hot arrays
        ref = np.zeros((40, 40), np.int32)
        pred = ref.copy()
        ref[10:30, 10:20] = 1
        ref[14:20, 12:18] = 2
        pred[12:32, 10:20] = 1
        pred[16:22, 12:18] = 2
        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=MaximizeMergeMatching(
                matching_metric=Metric.ASSD, matching_threshold=1.0
            ),
            segmentation_class_groups=SegmentationClassGroups(
                {"Part": LabelPartGroup([1], [2], False)}
            ),
            instance_metrics=[Metric.DSC],
        )
        unit = evaluator.evaluate(pred, ref, voxelspacing=(1.0, 1.0))
        aniso = evaluator.evaluate(pred, ref, voxelspacing=(3.0, 1.0))
        self.assertEqual(unit["part"].tp, 1)
        self.assertEqual(aniso["part"].tp, 0)

    def test_onehot_iou_matching_uses_flattened_arrays(self):
        # IoU/DSC matching on one-hot data is not restricted to channel 0, so it
        # agrees with the IoU the evaluator reports (400/600 here, below 0.8)
        ref = np.zeros((40, 40), np.uint16)
        ref[10:30, 10:20] = 1
        ref[10:30, 20:25] = 2
        pred = np.zeros_like(ref)
        pred[10:30, 10:25] = 1
        for matcher in (
            NaiveThresholdMatching(matching_threshold=0.8),
            MaximizeMergeMatching(matching_threshold=0.8),
        ):
            with self.subTest(matcher=type(matcher).__name__):
                evaluator = Panoptica_Evaluator(
                    expected_input=InputType.SEMANTIC,
                    instance_approximator=OneHotConnectedComponentsInstanceApproximator(),
                    instance_matcher=matcher,
                    segmentation_class_groups=SegmentationClassGroups(
                        {"c": ([1, 2], False)}
                    ),
                    instance_metrics=[Metric.IOU],
                )
                self.assertEqual(evaluator.evaluate(pred, ref)["c"].tp, 0)

    def test_onehot_detection_with_numpy_label_count(self):
        # n_ref_labels can be a NumPy scalar of the input dtype: uint8(255) + 1
        # wraps to 0, which must not prevent recognising flattened one-hot data
        orig_shape = (2, 3)
        stacked = np.zeros((256, *orig_shape), np.uint16)
        stacked[0, 0, 1] = 1
        context = MatchingContext(
            n_ref_labels=np.uint8(255), processing_pair_orig_shape=orig_shape
        )
        restored = _spatial_instance_map(stacked.ravel(), context, Metric.ASSD)
        np.testing.assert_array_equal(restored, stacked[0])

    def test_1d_input_matching(self):
        # A real 1-D input is not flattened one-hot data and must not be reshaped
        ref = np.zeros(50, np.uint16)
        pred = ref.copy()
        ref[10:20] = 1
        pred[11:21] = 1
        for matching_metric, threshold in ((Metric.IOU, 0.5), (Metric.ASSD, 1.5)):
            with self.subTest(matching_metric=matching_metric.name):
                evaluator = Panoptica_Evaluator(
                    expected_input=InputType.SEMANTIC,
                    instance_approximator=ConnectedComponentsInstanceApproximator(),
                    instance_matcher=NaiveThresholdMatching(
                        matching_metric=matching_metric, matching_threshold=threshold
                    ),
                    instance_metrics=[Metric.DSC],
                )
                self.assertEqual(evaluator.evaluate(pred, ref)["ungrouped"].tp, 1)


class Test_Matching_Dilation(unittest.TestCase):
    """matching_dilation grows instances (without overlap) for matching only."""

    def setUp(self) -> None:
        disable_citation_reminder()
        return super().setUp()

    def _gap_pair(self):
        ref = np.zeros((30, 40), np.uint16)
        pred = ref.copy()
        ref[10:16, 10:16] = 1
        pred[10:16, 17:23] = 1  # one background voxel between them along axis 1
        # IoU after growing both by 2 (unit spacing): 0.128
        return pred, ref

    def _evaluator(self, matcher_cls, matching_dilation):
        return Panoptica_Evaluator(
            expected_input=InputType.UNMATCHED_INSTANCE,
            instance_matcher=matcher_cls(
                matching_metric=Metric.IOU,
                matching_threshold=0.1,
                matching_dilation=matching_dilation,
            ),
            instance_metrics=[Metric.DSC],
        )

    def test_expand_labels_matches_skimage(self):
        import inspect

        from skimage.segmentation import expand_labels

        # expand_labels only accepts spacing from scikit-image 0.23 on; panoptica
        # supports 0.22, so compare anisotropic spacing only where available
        has_spacing = "spacing" in inspect.signature(expand_labels).parameters
        rng = np.random.default_rng(0)
        arr = np.zeros((40, 50), np.int32)
        for label in range(1, 9):
            y, x = rng.integers(0, 38, 2)
            arr[y : y + 2, x : x + 2] = label
        np.testing.assert_array_equal(
            _expand_labels(arr, 3, (1.0, 1.0)), expand_labels(arr, 3)
        )
        if not has_spacing:
            return
        for distance, spacing in ((4, (2.0, 1.0)), (2.5, (1.0, 0.5))):
            with self.subTest(distance=distance, spacing=spacing):
                np.testing.assert_array_equal(
                    _expand_labels(arr, distance, spacing),
                    expand_labels(arr, distance, spacing=spacing),
                )

    def test_dilation_matches_nearby_instances(self):
        pred, ref = self._gap_pair()
        for matcher_cls in (
            NaiveThresholdMatching,
            MaxBipartiteMatching,
            MaximizeMergeMatching,
        ):
            with self.subTest(matcher=matcher_cls.__name__):
                plain = self._evaluator(matcher_cls, None).evaluate(pred, ref)
                dilated = self._evaluator(matcher_cls, 2.0).evaluate(pred, ref)
                self.assertEqual(plain["ungrouped"].tp, 0)
                self.assertEqual(dilated["ungrouped"].tp, 1)
                # Evaluated metrics use the original (non-overlapping) masks
                self.assertEqual(dilated["ungrouped"].sq_dsc, 0.0)

    def test_dilation_in_voxelspacing_units(self):
        pred, ref = self._gap_pair()
        evaluator = self._evaluator(NaiveThresholdMatching, 2.0)
        # The gap is 1 voxel along axis 1: 1 unit with spacing 1, 4 units with spacing 4
        unit = evaluator.evaluate(pred, ref, voxelspacing=(1.0, 1.0))
        coarse = evaluator.evaluate(pred, ref, voxelspacing=(1.0, 4.0))
        self.assertEqual(unit["ungrouped"].tp, 1)
        self.assertEqual(coarse["ungrouped"].tp, 0)

    def test_dilation_does_not_merge_neighbours(self):
        ref = np.zeros((20, 40), np.uint16)
        pred = ref.copy()
        ref[5:10, 10:15] = 1
        ref[5:10, 22:27] = 2
        pred[5:10, 16:20] = 1  # 1 voxel from reference 1, 2 voxels from reference 2
        matcher = NaiveThresholdMatching(
            matching_metric=Metric.IOU, matching_threshold=0.1, matching_dilation=2.0
        )
        matched = matcher.match_instances(
            UnmatchedInstancePair(prediction_arr=pred, reference_arr=ref)
        )
        self.assertEqual(matched.matched_instances, [1])
        # The grown reference instances stay separate labels
        grown = _expand_labels(ref, 2.0)
        self.assertEqual(sorted(np.unique(grown)), [0, 1, 2])

    def test_zero_dilation_is_unchanged(self):
        pred, ref = self._gap_pair()
        pred[10:16, 14:17] = 1  # now overlapping
        for dilation in (None, 0):
            with self.subTest(dilation=dilation):
                result = self._evaluator(NaiveThresholdMatching, dilation).evaluate(
                    pred, ref
                )
                self.assertEqual(result["ungrouped"].tp, 1)
                self.assertAlmostEqual(
                    result["ungrouped"].sq_dsc,
                    Metric.DSC(reference_arr=ref, prediction_arr=pred),
                )

    def test_invalid_dilation(self):
        for dilation in (-1.0, "2", True, float("nan"), float("inf"), 1j):
            with self.subTest(dilation=dilation):
                with self.assertRaises(ValueError):
                    NaiveThresholdMatching(matching_dilation=dilation)

    def test_part_labels_and_onehot_not_supported(self):
        # Rejected when the evaluator is built, before any group is evaluated
        groups = SegmentationClassGroups(
            {"a": LabelGroup([1]), "Part": LabelPartGroup([1], [2], False)}
        )
        setups = {
            "part": dict(
                instance_approximator=ConnectedComponentsInstanceApproximator(),
                segmentation_class_groups=groups,
            ),
            "onehot": dict(
                instance_approximator=OneHotConnectedComponentsInstanceApproximator(),
            ),
        }
        for name, setup in setups.items():
            with self.subTest(input=name):
                with self.assertRaises(ValueError):
                    Panoptica_Evaluator(
                        expected_input=InputType.SEMANTIC,
                        instance_matcher=NaiveThresholdMatching(matching_dilation=1.0),
                        instance_metrics=[Metric.DSC],
                        **setup,
                    )
        # Direct matcher use with a part-group context is rejected as well
        pred, ref = self._gap_pair()
        with self.assertRaises(ValueError):
            NaiveThresholdMatching(matching_dilation=1.0).match_instances(
                UnmatchedInstancePair(prediction_arr=pred, reference_arr=ref),
                label_group=LabelPartGroup([1], [2], False),
            )

    def test_dilation_not_limited_by_array_border(self):
        # Instances touching the array border (as after cropping) must grow as if
        # the array were larger
        from skimage.segmentation import expand_labels

        ref = np.zeros((6, 12), np.uint16)
        pred = ref.copy()
        ref[:, 0:3] = 1
        pred[:, 6:9] = 1
        matcher = NaiveThresholdMatching(matching_dilation=4.0)
        scoring, _ = matcher._scoring_pair(
            UnmatchedInstancePair(prediction_arr=pred, reference_arr=ref), None
        )
        big_ref = expand_labels(np.pad(ref, 10), 4.0)
        big_pred = expand_labels(np.pad(pred, 10), 4.0)
        self.assertAlmostEqual(
            Metric.IOU(
                reference_arr=scoring.reference_arr,
                prediction_arr=scoring.prediction_arr,
            ),
            Metric.IOU(reference_arr=big_ref, prediction_arr=big_pred),
        )

    def test_dilation_padding_per_axis(self):
        ref = np.zeros((20, 10, 10), np.uint16)
        pred = ref.copy()
        ref[5:10, 3:6, 3:6] = 1
        pred[11:16, 3:6, 3:6] = 1
        matcher = NaiveThresholdMatching(matching_dilation=2.0)
        scoring, _ = matcher._scoring_pair(
            UnmatchedInstancePair(prediction_arr=pred, reference_arr=ref),
            MatchingContext(voxelspacing=(0.5, 1.0, 1.0)),
        )
        # 2 / 0.5 = 4 voxels of padding on the fine axis, 2 on the others
        self.assertEqual(scoring.reference_arr.shape, (28, 14, 14))

    def test_dilated_1d_input_not_mistaken_for_onehot(self):
        # After padding, a real 1-D array of length 20 has the size a one-hot array
        # (n_ref_labels + 1) * 10 would have for the original length 10
        ref = np.zeros(10, np.uint16)
        pred = ref.copy()
        ref[2:4] = 1
        pred[6:8] = 1
        matcher = NaiveThresholdMatching(
            matching_metric=Metric.CEDI, matching_threshold=3.0, matching_dilation=5.0
        )
        matched = matcher.match_instances(
            UnmatchedInstancePair(prediction_arr=pred, reference_arr=ref),
            n_ref_labels=1,
            processing_pair_orig_shape=(10,),
        )
        # The expanded instances' centres are 4 apart, more than the threshold of 3
        self.assertEqual(matched.matched_instances, [])
