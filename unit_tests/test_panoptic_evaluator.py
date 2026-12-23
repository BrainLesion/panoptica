# Call 'python -m unittest' on this folder
# coverage run -m unittest
# coverage report
# coverage html
import unittest

import numpy as np

from panoptica.utils.citation_reminder import disable_citation_reminder
from panoptica import InputType
from panoptica.instance_approximator import ConnectedComponentsInstanceApproximator
from panoptica.instance_matcher import MaximizeMergeMatching, NaiveThresholdMatching
from panoptica.metrics import Metric
from panoptica.panoptica_evaluator import Panoptica_Evaluator
from panoptica.panoptica_result import MetricCouldNotBeComputedException
from panoptica.utils.processing_pair import SemanticPair
from panoptica.utils.label_group import LabelPartGroup
from panoptica.utils.segmentation_class import SegmentationClassGroups
import sys
from pathlib import Path

from unittest import mock
from panoptica.utils.input_check_and_conversion.sanity_checker import (
    sanity_check_and_convert_to_array,
    INPUTDTYPE,
    _InputDataTypeChecker,
    print_available_package_to_input_handlers,
)


class Test_Example_Scripts(unittest.TestCase):
    def setUp(self) -> None:
        disable_citation_reminder()
        return super().setUp()

    def test_example_scripts(self):
        directory = Path(__file__).parent.parent.joinpath("examples")

        print(directory)
        if not directory.exists():
            self.skipTest(f"directory {directory} does not exist")

        sys.path.append(str(directory))

        from examples.example_spine_semantic import main

        main()

        from examples.example_spine_instance import main

        main()

        from examples.example_spine_instance_config import main

        main()


class Test_Panoptica_Evaluator(unittest.TestCase):
    def setUp(self) -> None:
        disable_citation_reminder()
        return super().setUp()

    def test_simple_evaluation(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 1
        b[20:35, 10:20] = 2

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
        )

        result = evaluator.evaluate(b, a)["ungrouped"]
        print(result)
        self.assertEqual(result.tp, 1)
        self.assertEqual(result.fp, 0)
        self.assertEqual(result.sq, 0.75)
        self.assertEqual(result.pq, 0.75)
        self.assertAlmostEqual(result.global_bin_dsc, 0.8571428571428571)

    @mock.patch.object(
        INPUTDTYPE.SITK.value, "are_requirements_fulfilled", return_value=False
    )
    @mock.patch.object(
        INPUTDTYPE.NIBABEL.value, "are_requirements_fulfilled", return_value=False
    )
    @mock.patch.object(
        INPUTDTYPE.TORCH.value, "are_requirements_fulfilled", return_value=False
    )
    def test_simple_evaluation_without_inputpackages(self, *args):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 1
        b[20:35, 10:20] = 2

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
        )

        result = evaluator.evaluate(b, a)["ungrouped"]
        print(result)
        self.assertEqual(result.tp, 1)
        self.assertEqual(result.fp, 0)
        self.assertEqual(result.sq, 0.75)
        self.assertEqual(result.pq, 0.75)
        self.assertAlmostEqual(result.global_bin_dsc, 0.8571428571428571)

    def test_simple_evaluation_instance_multiclass(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:30, 10:20] = 1
        a[30:40, 10:20] = 3
        b[20:35, 10:20] = 2

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.UNMATCHED_INSTANCE,
            instance_matcher=NaiveThresholdMatching(),
        )

        result = evaluator.evaluate(b, a)["ungrouped"]
        print(result)
        self.assertAlmostEqual(result.global_bin_dsc, 0.8571428571428571)
        self.assertEqual(result.tp, 1)
        self.assertEqual(result.fp, 0)
        self.assertEqual(result.fn, 1)
        self.assertAlmostEqual(result.sq, 0.6666666666666666)
        self.assertAlmostEqual(result.pq, 0.4444444444444444)

    def test_simple_evaluation_instance_multiclass_allmetrics(self):
        metrics = [m for m in Metric]
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:30, 10:20] = 1
        a[30:40, 10:20] = 3
        b[20:35, 10:20] = 2

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.UNMATCHED_INSTANCE,
            instance_matcher=NaiveThresholdMatching(),
            global_metrics=metrics,
            instance_metrics=metrics,
        )

        result = evaluator.evaluate(b, a)["ungrouped"]
        print(result)
        self.assertAlmostEqual(result.global_bin_dsc, 0.8571428571428571)
        self.assertEqual(result.tp, 1)
        self.assertEqual(result.fp, 0)
        self.assertEqual(result.fn, 1)
        self.assertAlmostEqual(result.sq, 0.6666666666666666)
        self.assertAlmostEqual(result.pq, 0.4444444444444444)
        #
        self.assertEqual(result.global_bin_cedi, 2.5)
        self.assertEqual(result.global_bin_hd, 5.0)
        self.assertEqual(result.global_bin_hd95, 5.0)
        self.assertEqual(result.global_bin_rvd, -0.25)
        self.assertEqual(result.global_bin_rvae, 0.25)
        self.assertEqual(result.sq_cedi, 2.5)
        self.assertEqual(result.sq_hd, 5.0)
        self.assertEqual(result.sq_rvd, 0.5)

    def test_simple_evaluation_DSC(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 1
        b[20:35, 10:20] = 2

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
        )

        result = evaluator.evaluate(b, a)["ungrouped"]
        print(result)
        self.assertEqual(result.tp, 1)
        self.assertEqual(result.fp, 0)
        self.assertEqual(result.sq, 0.75)
        self.assertEqual(result.pq, 0.75)

    def test_simple_evaluation_DSC_partial(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 1
        b[20:35, 10:20] = 2

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(matching_metric=Metric.DSC),
            instance_metrics=[Metric.DSC],
        )

        result = evaluator.evaluate(b, a)["ungrouped"]
        print(result)
        self.assertEqual(result.tp, 1)
        self.assertEqual(result.fp, 0)
        with self.assertRaises(MetricCouldNotBeComputedException):
            _ = result.sq
        # must be none because no IOU has been calculated
        with self.assertRaises(MetricCouldNotBeComputedException):
            _ = result.pq
        self.assertEqual(result.rq, 1.0)

    def test_simple_evaluation_ASSD(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 1
        b[20:35, 10:20] = 2

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(
                matching_metric=Metric.ASSD,
                matching_threshold=1.0,
            ),
        )

        result = evaluator.evaluate(b, a)["ungrouped"]
        print(result)
        self.assertEqual(result.tp, 1)
        self.assertEqual(result.fp, 0)
        self.assertEqual(result.sq, 0.75)
        self.assertEqual(result.pq, 0.75)

    def test_simple_evaluation_ASSD_negative(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 1
        b[20:35, 10:20] = 2

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(
                matching_metric=Metric.ASSD,
                matching_threshold=0.5,
            ),
        )

        result = evaluator.evaluate(b, a)["ungrouped"]
        print(result)
        self.assertEqual(result.tp, 0)
        self.assertEqual(result.fp, 1)
        self.assertEqual(result.sq, 0.0)
        self.assertEqual(result.pq, 0.0)
        self.assertEqual(result.sq_assd, np.inf)

    def test_simple_evaluation_NSD_DM_anisotropic(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 1
        b[20:35, 10:20] = 2
        voxelspacing = (2.0, 0.5)

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
            instance_metrics=[Metric.NSD_DM],
        )

        result = evaluator.evaluate(b, a, voxelspacing=voxelspacing)["ungrouped"]
        self.assertEqual(result.tp, 1)
        # The evaluator crops each instance pair before computing the metric; the
        # result must equal the metric computed directly on the full arrays.
        expected = Metric.NSD_DM(
            reference_arr=a != 0, prediction_arr=b != 0, voxelspacing=voxelspacing
        )
        self.assertAlmostEqual(result.sq_nsd_dm, expected)
        self.assertGreater(result.sq_nsd_dm, 0.0)
        self.assertLess(result.sq_nsd_dm, 1.0)

    def test_simple_evaluation_NSD_DM_no_match(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 1
        b[5:10, 30:40] = 1

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
            instance_metrics=[Metric.NSD_DM],
        )

        result = evaluator.evaluate(b, a)["ungrouped"]
        self.assertEqual(result.tp, 0)
        self.assertEqual(result.sq_nsd_dm, 0.0)

    def test_simple_evaluation_NSD_DM_global_disjoint(self):
        # The masks share no voxel, but their surfaces touch (case_simple_nooverlap)
        pred_arr = np.array(
            [
                [0, 1, 0, 1],
                [0, 1, 0, 1],
                [0, 1, 0, 0],
                [0, 1, 0, 0],
            ]
        )
        ref_arr = np.array(
            [
                [1, 0, 1, 0],
                [1, 0, 1, 0],
                [1, 0, 1, 1],
                [1, 0, 1, 1],
            ]
        )

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
            instance_metrics=[Metric.DSC],
            global_metrics=[Metric.DSC, Metric.NSD_DM],
        )

        result = evaluator.evaluate(pred_arr, ref_arr)["ungrouped"]
        self.assertEqual(result.global_bin_dsc, 0.0)
        self.assertGreater(result.global_bin_nsd_dm, 0.0)

    def _evaluate_NSD_DM_part_group(self, shape):
        # A thing (label 1) with a part (label 2) inside it
        arr = np.zeros(shape, dtype=np.uint16)
        arr[tuple(slice(5, 20) for _ in shape)] = 1
        arr[tuple(slice(10, 15) for _ in shape)] = 2

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
            segmentation_class_groups=SegmentationClassGroups(
                {"part": LabelPartGroup([1], [2], False)}
            ),
            instance_metrics=[Metric.DSC, Metric.NSD_DM],
        )
        return evaluator.evaluate(arr, arr.copy())

    def test_NSD_DM_rejects_part_group_2D(self):
        # The class axis of the one-hot data must not be scored as a spatial axis
        with self.assertRaisesRegex(ValueError, "LabelPartGroup"):
            self._evaluate_NSD_DM_part_group((25, 25))

    def test_NSD_DM_rejects_part_group_3D(self):
        with self.assertRaisesRegex(ValueError, "LabelPartGroup"):
            self._evaluate_NSD_DM_part_group((25, 25, 25))

    def test_pred_empty(self):
        a = np.zeros([50, 50], np.uint16)
        b = a.copy()
        a[20:40, 10:20] = 1
        # b[20:35, 10:20] = 2

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
        )

        result = evaluator.evaluate(b, a)["ungrouped"]
        print(result)
        self.assertEqual(result.tp, 0)
        self.assertEqual(result.fp, 0)
        self.assertEqual(result.fn, 1)
        self.assertEqual(result.sq, 0.0)
        self.assertEqual(result.pq, 0.0)
        self.assertEqual(result.global_bin_dsc, 0.0)
        self.assertEqual(result.sq_assd, np.inf)

    def test_no_TP_but_overlap(self):
        a = np.zeros([50, 50], np.uint16)
        b = a.copy()
        a[20:40, 10:20] = 1
        b[20:25, 10:15] = 2

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
        )

        result = evaluator.evaluate(b, a)["ungrouped"]
        print(result)
        self.assertEqual(result.tp, 0)
        self.assertEqual(result.fp, 1)
        self.assertEqual(result.fn, 1)
        self.assertEqual(result.sq, 0)
        self.assertEqual(result.pq, 0)
        # self.assertTrue(np.isnan(result.sq))
        # self.assertTrue(np.isnan(result.pq))
        self.assertAlmostEqual(result.global_bin_dsc, 0.22222222222)
        self.assertEqual(result.sq_assd, np.inf)
        self.assertTrue(np.isnan(result.sq_rvd))

    def test_ref_empty(self):
        a = np.zeros([50, 50], np.uint16)
        b = a.copy()
        # a[20:40, 10:20] = 1
        b[20:35, 10:20] = 2

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
        )

        result = evaluator.evaluate(b, a)["ungrouped"]
        print(result)
        self.assertEqual(result.tp, 0)
        self.assertEqual(result.fp, 1)
        self.assertEqual(result.fn, 0)
        self.assertEqual(result.sq, 0.0)
        self.assertEqual(result.pq, 0.0)
        self.assertEqual(result.sq_assd, np.inf)

    def test_both_empty(self):
        a = np.zeros([50, 50], np.uint16)
        b = a.copy()
        # a[20:40, 10:20] = 1
        # b[20:35, 10:20] = 2

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
        )

        result = evaluator.evaluate(b, a)["ungrouped"]
        print(result)
        self.assertEqual(result.tp, 0)
        self.assertEqual(result.fp, 0)
        self.assertEqual(result.fn, 0)
        self.assertTrue(np.isnan(result.sq))
        self.assertTrue(np.isnan(result.pq))
        self.assertTrue(np.isnan(result.sq_assd))

    def test_dtype_evaluation(self):
        ddtypes = [
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
        ]
        dtype_combinations = [(a, b) for a in ddtypes for b in ddtypes]
        for da, db in dtype_combinations:
            a = np.zeros([50, 50], dtype=da)
            b = a.copy().astype(db)
            a[20:40, 10:20] = 1
            b[20:35, 10:20] = 2

            evaluator = Panoptica_Evaluator(
                expected_input=InputType.SEMANTIC,
                instance_approximator=ConnectedComponentsInstanceApproximator(),
                instance_matcher=NaiveThresholdMatching(),
            )

            result = evaluator.evaluate(b, a)["ungrouped"]
            print(result)
            self.assertEqual(result.tp, 1)
            self.assertEqual(result.fp, 0)
            self.assertEqual(result.sq, 0.75)
            self.assertEqual(result.pq, 0.75)

    def test_simple_evaluation_maximize_matcher(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 1
        b[20:35, 10:20] = 2

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=MaximizeMergeMatching(),
        )

        result = evaluator.evaluate(b, a)["ungrouped"]
        print(result)
        self.assertEqual(result.tp, 1)
        self.assertEqual(result.fp, 0)
        self.assertEqual(result.sq, 0.75)
        self.assertEqual(result.pq, 0.75)

    def test_simple_evaluation_maximize_matcher_overlaptwo(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 1
        b[20:35, 10:20] = 2
        b[36:38, 10:20] = 3

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=MaximizeMergeMatching(),
        )

        result = evaluator.evaluate(b, a)["ungrouped"]
        print(result)
        self.assertEqual(result.tp, 1)
        self.assertEqual(result.fp, 0)
        self.assertEqual(result.sq, 0.85)
        self.assertEqual(result.pq, 0.85)

    def test_simple_evaluation_maximize_matcher_overlap(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 1
        b[20:35, 10:20] = 2
        b[36:38, 10:20] = 3
        # match the two above to 1 and the 4 to nothing (FP)
        b[39:47, 10:20] = 4

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=MaximizeMergeMatching(),
        )

        result = evaluator.evaluate(b, a)["ungrouped"]
        print(result)
        self.assertEqual(result.tp, 1)
        self.assertEqual(result.fp, 1)
        self.assertEqual(result.sq, 0.85)
        self.assertAlmostEqual(result.pq, 0.56666666)
        self.assertAlmostEqual(result.rq, 0.66666666)
        self.assertAlmostEqual(result.sq_dsc, 0.9189189189189)

    def test_single_instance_mode(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 5
        b[20:35, 10:20] = 5

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
            segmentation_class_groups=SegmentationClassGroups({"organ": (5, True)}),
        )

        result = evaluator.evaluate(b, a)["organ"]
        print(result)
        self.assertEqual(result.tp, 1)
        self.assertEqual(result.fp, 0)
        self.assertEqual(result.sq, 0.75)
        self.assertEqual(result.pq, 0.75)

    def test_skip_groups(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 5
        b[20:35, 10:20] = 5
        a[5:15, 30:40] = 7
        b[5:15, 30:40] = 7

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
            segmentation_class_groups=SegmentationClassGroups(
                {"organ_a": (5, True), "organ_b": (7, True)}
            ),
        )

        # without skipping, both groups are evaluated
        full = evaluator.evaluate(b, a)
        self.assertEqual(set(full.keys()), {"organ_a", "organ_b"})

        # a skipped group is omitted from the result and not evaluated
        skipped = evaluator.evaluate(b, a, skip_groups=["organ_b"])
        self.assertEqual(set(skipped.keys()), {"organ_a"})
        self.assertNotIn("organ_b", skipped)

        # unknown names are ignored (with a warning), never "skip everything"
        none_skipped = evaluator.evaluate(b, a, skip_groups=["does_not_exist"])
        self.assertEqual(set(none_skipped.keys()), {"organ_a", "organ_b"})

    def test_single_instance_mode_nooverlap(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 5
        b[5:15, 30:50] = 5

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
            segmentation_class_groups=SegmentationClassGroups({"organ": (5, True)}),
        )

        result = evaluator.evaluate(b, a)["organ"]
        print(result)
        self.assertEqual(result.tp, 1)
        self.assertEqual(result.fp, 0)
        self.assertEqual(result.sq, 0.0)
        self.assertEqual(result.pq, 0.0)
        self.assertEqual(result.global_bin_dsc, 0.0)
