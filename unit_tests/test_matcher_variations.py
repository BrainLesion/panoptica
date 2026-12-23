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
from panoptica.instance_approximator import ConnectedComponentsInstanceApproximator
from panoptica.instance_matcher import (
    NaiveThresholdMatching,
    MaxBipartiteMatching,
    MaximizeMergeMatching,
)
from panoptica.metrics import Metric
from panoptica.utils.label_group import LabelPartGroup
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


class Test_Matcher_Metric_Direction(unittest.TestCase):
    """Matchers must treat lower scores as better for metrics like ASSD."""

    def setUp(self) -> None:
        disable_citation_reminder()
        return super().setUp()

    def test_bipartite_prefers_more_valid_matches(self):
        # ASSD costs: ref 1 - pred 1: 1, ref 1 - pred 2: 9.5, ref 2 - pred 1: 19,
        # ref 2 - pred 2: no overlap. The diagonal (1 + invalid) must not beat the
        # two valid off-diagonal matches (9.5 + 19).
        matcher = MaxBipartiteMatching(
            matching_metric=Metric.ASSD, matching_threshold=20.0
        )
        mm_pairs = [(1.0, (1, 1)), (9.5, (1, 2)), (19.0, (2, 1))]
        cost_matrix, valid = matcher._create_cost_matrix(
            [1, 2], [1, 2], mm_pairs, matching_threshold=20.0
        )
        labelmap = matcher._solve_bipartite_matching(cost_matrix, valid, [1, 2], [1, 2])
        self.assertEqual(labelmap.get_one_to_one_dictionary(), {2: 1, 1: 2})

    def test_bipartite_negative_scores(self):
        # RVD is lower-is-better and can be negative: three references, each with a
        # one-voxel prediction inside, all score -0.9 and must all be matched
        matcher = MaxBipartiteMatching(
            matching_metric=Metric.RVD, matching_threshold=0.5
        )
        mm_pairs = [(-0.9, (i, i)) for i in (1, 2, 3)]
        cost_matrix, valid = matcher._create_cost_matrix(
            [1, 2, 3], [1, 2, 3], mm_pairs, matching_threshold=0.5
        )
        labelmap = matcher._solve_bipartite_matching(
            cost_matrix, valid, [1, 2, 3], [1, 2, 3]
        )
        self.assertEqual(labelmap.get_one_to_one_dictionary(), {1: 1, 2: 2, 3: 3})

        ref = np.zeros((10, 40), np.uint16)
        pred = ref.copy()
        for i, start in enumerate((2, 15, 28), start=1):
            ref[2:4, start : start + 5] = i
            pred[2, start] = i
        self.assertEqual(self._evaluate(matcher, pred, ref).tp, 3)

    def _evaluate(self, matcher, pred, ref):
        evaluator = Panoptica_Evaluator(
            expected_input=InputType.UNMATCHED_INSTANCE,
            instance_matcher=matcher,
            instance_metrics=[Metric.ASSD],
        )
        return evaluator.evaluate(pred, ref)["ungrouped"]

    def _close_and_far_predictions(self):
        # one reference, two overlapping predictions: 1 is close, 2 is far
        ref = np.zeros((40, 40), np.uint16)
        pred = ref.copy()
        ref[10:30, 10:20] = 1
        pred[10:29, 10:20] = 1
        pred[25:38, 15:25] = 2
        return pred, ref

    def test_max_bipartite_prefers_lower_distance(self):
        pred, ref = self._close_and_far_predictions()
        result = self._evaluate(
            MaxBipartiteMatching(matching_metric=Metric.ASSD, matching_threshold=10.0),
            pred,
            ref,
        )
        expected = Metric.ASSD(
            reference_arr=ref,
            prediction_arr=pred,
            pred_instance_idx=1,
            ref_instance_idx=1,
        )
        self.assertEqual(result.tp, 1)
        self.assertEqual(result.fp, 1)
        self.assertAlmostEqual(result.sq_assd, expected)

    def test_max_bipartite_matches_distance_above_one(self):
        # A valid match with an ASSD above 1 must still count as a match
        ref = np.zeros((50, 40), np.uint16)
        pred = ref.copy()
        ref[5:35, 10:20] = 1
        pred[11:41, 10:20] = 1  # shifted 6 voxels: ASSD ~1.45
        expected = Metric.ASSD(reference_arr=ref, prediction_arr=pred)
        self.assertGreater(expected, 1.0)
        result = self._evaluate(
            MaxBipartiteMatching(matching_metric=Metric.ASSD, matching_threshold=10.0),
            pred,
            ref,
        )
        self.assertEqual(result.tp, 1)
        self.assertAlmostEqual(result.sq_assd, expected)

    def test_maximize_merge_rejects_worse_distance(self):
        pred, ref = self._close_and_far_predictions()
        result = self._evaluate(
            MaximizeMergeMatching(matching_metric=Metric.ASSD, matching_threshold=10.0),
            pred,
            ref,
        )
        expected = Metric.ASSD(
            reference_arr=ref,
            prediction_arr=pred,
            pred_instance_idx=1,
            ref_instance_idx=1,
        )
        # merging the far prediction would make the ASSD worse, so it stays a FP
        self.assertEqual(result.tp, 1)
        self.assertEqual(result.fp, 1)
        self.assertAlmostEqual(result.sq_assd, expected)

    def test_maximize_merge_accepts_better_distance(self):
        # the reference is split into two predicted halves; merging them lowers the ASSD
        ref = np.zeros((40, 40), np.uint16)
        pred = ref.copy()
        ref[5:35, 10:20] = 1
        pred[5:20, 10:20] = 1
        pred[20:35, 10:22] = 2
        result = self._evaluate(
            MaximizeMergeMatching(matching_metric=Metric.ASSD, matching_threshold=3.0),
            pred,
            ref,
        )
        expected = Metric.ASSD(
            reference_arr=ref, prediction_arr=(pred > 0).astype(np.uint16)
        )
        self.assertEqual(result.tp, 1)
        self.assertEqual(result.fp, 0)
        self.assertAlmostEqual(result.sq_assd, expected)
