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

    def test_global_metrics_use_voxelspacing(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 1
        b[18:35, 12:22] = 1
        voxelspacing = (2.0, 0.5)

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
            instance_metrics=[Metric.DSC],
            global_metrics=[Metric.ASSD, Metric.HD95, Metric.NSD],
        )

        result = evaluator.evaluate(b, a, voxelspacing=voxelspacing)["ungrouped"]
        for metric in (Metric.ASSD, Metric.HD95, Metric.NSD):
            with self.subTest(metric=metric.name):
                expected = metric(
                    reference_arr=a, prediction_arr=b, voxelspacing=voxelspacing
                )
                self.assertAlmostEqual(
                    getattr(result, f"global_bin_{metric.name.lower()}"), expected
                )

    def test_global_metrics_default_voxelspacing(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 1
        b[18:35, 12:22] = 1

        evaluator = Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
            instance_metrics=[Metric.DSC],
            global_metrics=[Metric.ASSD, Metric.HD95, Metric.NSD],
        )

        # Without voxelspacing, unit spacing is used, as for instance metrics
        result = evaluator.evaluate(b, a)["ungrouped"]
        for metric in (Metric.ASSD, Metric.HD95, Metric.NSD):
            with self.subTest(metric=metric.name):
                expected = metric(
                    reference_arr=a, prediction_arr=b, voxelspacing=(1.0, 1.0)
                )
                self.assertAlmostEqual(
                    getattr(result, f"global_bin_{metric.name.lower()}"), expected
                )

    def _metric_kwargs_evaluator(self, metric_kwargs, metrics):
        return Panoptica_Evaluator(
            expected_input=InputType.SEMANTIC,
            instance_approximator=ConnectedComponentsInstanceApproximator(),
            instance_matcher=NaiveThresholdMatching(),
            instance_metrics=metrics,
            global_metrics=metrics,
            metric_kwargs=metric_kwargs,
        )

    def _metric_kwargs_arrays(self):
        a = np.zeros([50, 50], dtype=np.uint16)
        b = a.copy().astype(a.dtype)
        a[20:40, 10:20] = 1
        b[19:37, 11:21] = 1  # IoU ~0.67, so the instances are matched
        return a, b

    def test_metric_kwargs_nsd_threshold(self):
        a, b = self._metric_kwargs_arrays()
        voxelspacing = (1.0, 1.0)
        default = Metric.NSD(
            reference_arr=a, prediction_arr=b, voxelspacing=voxelspacing
        )
        expected = Metric.NSD(
            reference_arr=a, prediction_arr=b, voxelspacing=voxelspacing, threshold=3.0
        )
        self.assertNotEqual(default, expected)

        evaluator = self._metric_kwargs_evaluator(
            {Metric.NSD: {"threshold": 3.0}}, [Metric.NSD]
        )
        result = evaluator.evaluate(b, a, voxelspacing=voxelspacing)["ungrouped"]
        self.assertEqual(result.tp, 1)
        # instance metric (shared surface-distance cache) and global metric
        self.assertAlmostEqual(result.sq_nsd, expected)
        self.assertAlmostEqual(result.global_bin_nsd, expected)

    def test_metric_kwargs_nsd_threshold_voxelspacing(self):
        # The threshold is in the unit of voxelspacing, for instance and global metrics
        a, b = self._metric_kwargs_arrays()
        voxelspacing = (0.5, 0.5)
        expected = Metric.NSD(
            reference_arr=a, prediction_arr=b, voxelspacing=voxelspacing, threshold=2.0
        )

        evaluator = self._metric_kwargs_evaluator(
            {Metric.NSD: {"threshold": 2.0}}, [Metric.NSD]
        )
        result = evaluator.evaluate(b, a, voxelspacing=voxelspacing)["ungrouped"]
        self.assertEqual(result.tp, 1)
        self.assertAlmostEqual(result.sq_nsd, expected)
        self.assertAlmostEqual(result.global_bin_nsd, expected)

    def test_metric_kwargs_connectivity(self):
        # Connectivity changes the border of curved shapes (not of rectangles)
        yy, xx = np.mgrid[:50, :50]
        a = ((yy - 25) ** 2 + (xx - 25) ** 2 <= 12**2).astype(np.uint16)
        b = ((yy - 26) ** 2 + (xx - 24) ** 2 <= 11**2).astype(np.uint16)
        expected = Metric.ASSD(
            reference_arr=a, prediction_arr=b, voxelspacing=(1.0, 1.0), connectivity=2
        )
        default = Metric.ASSD(
            reference_arr=a, prediction_arr=b, voxelspacing=(1.0, 1.0)
        )
        self.assertNotEqual(default, expected)

        evaluator = self._metric_kwargs_evaluator(
            {Metric.ASSD: {"connectivity": 2}}, [Metric.ASSD, Metric.HD]
        )
        result = evaluator.evaluate(b, a)["ungrouped"]
        self.assertAlmostEqual(result.sq_assd, expected)
        # HD has no setting, so it keeps the default connectivity
        self.assertAlmostEqual(
            result.sq_hd,
            Metric.HD(reference_arr=a, prediction_arr=b, voxelspacing=(1.0, 1.0)),
        )

    def test_metric_kwargs_default_unchanged(self):
        a, b = self._metric_kwargs_arrays()
        without = self._metric_kwargs_evaluator(None, [Metric.NSD, Metric.ASSD])
        empty = self._metric_kwargs_evaluator({}, [Metric.NSD, Metric.ASSD])
        r1 = without.evaluate(b, a)["ungrouped"]
        r2 = empty.evaluate(b, a)["ungrouped"]
        self.assertEqual(r1.sq_nsd, r2.sq_nsd)
        self.assertEqual(r1.sq_assd, r2.sq_assd)

    def test_metric_kwargs_copied(self):
        a, b = self._metric_kwargs_arrays()
        metric_kwargs = {Metric.NSD: {"threshold": 3.0}}
        evaluator = self._metric_kwargs_evaluator(metric_kwargs, [Metric.NSD])
        # Changing the caller's dict afterwards must not change the evaluator
        metric_kwargs[Metric.NSD]["threshold"] = 0.1
        metric_kwargs[Metric.DSC] = {"unknown": 1}
        result = evaluator.evaluate(b, a)["ungrouped"]
        self.assertAlmostEqual(
            result.sq_nsd,
            Metric.NSD(
                reference_arr=a,
                prediction_arr=b,
                voxelspacing=(1.0, 1.0),
                threshold=3.0,
            ),
        )

    def test_metric_kwargs_metric_not_evaluated_warns(self):
        with self.assertWarns(UserWarning):
            self._metric_kwargs_evaluator(
                {Metric.NSD: {"threshold": 2.0}}, [Metric.DSC, Metric.ASSD]
            )

    def test_metric_kwargs_invalid(self):
        for metric_kwargs in (
            {Metric.NSD: {"tolerance": 2.0}},  # misspelled / unknown name
            {Metric.DSC: {"threshold": 2.0}},  # DSC has no settings
            {Metric.NSD: {"voxelspacing": (1.0, 1.0)}},  # set via evaluate()
        ):
            with self.subTest(metric_kwargs=metric_kwargs):
                with self.assertRaises(ValueError):
                    self._metric_kwargs_evaluator(metric_kwargs, [Metric.NSD])
        with self.assertRaises(TypeError):
            self._metric_kwargs_evaluator({"NSD": {"threshold": 2.0}}, [Metric.NSD])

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
