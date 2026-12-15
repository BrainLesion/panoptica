# Call 'python -m unittest' on this folder
# coverage run -m unittest
# coverage report
# coverage html
import unittest
import warnings

import numpy as np

from panoptica.utils.citation_reminder import disable_citation_reminder
from panoptica.metrics import Metric
from panoptica.panoptica_result import (
    MetricCouldNotBeComputedException,
    PanopticaResult,
)
from panoptica.utils.edge_case_handling import EdgeCaseHandler, EdgeCaseResult
from unit_tests.unit_test_utils import (
    case_simple_identical,
    case_simple_nooverlap,
    case_simple_overpredicted,
    case_simple_shifted,
    case_simple_underpredicted,
    case_simple_overlap_but_large_discrepancy,
    case_multiple_overlapping_instances,
)


class Test_RVD(unittest.TestCase):
    # case_simple_nooverlap
    # case_simple_nooverlap
    # case_simple_overpredicted
    # case_simple_underpredicted

    def setUp(self) -> None:
        disable_citation_reminder()
        return super().setUp()

    def test_rvd_case_simple_identical(self):
        pred_arr, ref_arr = case_simple_identical()
        rvd = Metric.RVD(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            ref_instance_idx=1,
            pred_instance_idx=1,
        )
        self.assertEqual(rvd, 0.0)

    def test_rvd_case_simple_identical_idx(self):
        pred_arr, ref_arr = case_simple_identical()
        rvd = Metric.RVD(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(rvd, 0.0)

    def test_rvd_case_simple_nooverlap(self):
        pred_arr, ref_arr = case_simple_nooverlap()
        rvd = Metric.RVD(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(rvd, -0.4)

    def test_rvd_case_simple_overpredicted(self):
        pred_arr, ref_arr = case_simple_overpredicted()
        rvd = Metric.RVD(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(rvd, 1.5)

    def test_rvd_case_simple_underpredicted(self):
        pred_arr, ref_arr = case_simple_underpredicted()
        rvd = Metric.RVD(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(rvd, -0.6)


class Test_DSC(unittest.TestCase):
    def setUp(self) -> None:
        disable_citation_reminder()
        return super().setUp()

    def test_dsc_case_simple_identical(self):
        pred_arr, ref_arr = case_simple_identical()
        dsc = Metric.DSC(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(dsc, 1.0)

    def test_dsc_case_simple_identical_idx(self):
        pred_arr, ref_arr = case_simple_identical()
        dsc = Metric.DSC(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            ref_instance_idx=1,
            pred_instance_idx=1,
        )
        self.assertEqual(dsc, 1.0)

    def test_dsc_case_simple_identical_wrong_idx(self):
        pred_arr, ref_arr = case_simple_identical()
        dsc = Metric.DSC(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            ref_instance_idx=2,
            pred_instance_idx=2,
        )
        self.assertEqual(dsc, 0.0)

    def test_dsc_case_simple_nooverlap(self):
        pred_arr, ref_arr = case_simple_nooverlap()
        dsc = Metric.DSC(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(dsc, 0.0)

    def test_dsc_case_simple_overpredicted(self):
        pred_arr, ref_arr = case_simple_overpredicted()
        dsc = Metric.DSC(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(dsc, 0.5714285714285714)

    def test_dsc_case_simple_underpredicted(self):
        pred_arr, ref_arr = case_simple_underpredicted()
        dsc = Metric.DSC(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(dsc, 0.5714285714285714)

    def test_dsc_case_multiple_overlapping_instances(self):
        pred_arr, ref_arr = case_multiple_overlapping_instances()
        dsc = Metric.DSC(reference_arr=ref_arr, prediction_arr=pred_arr)
        print(dsc)
        self.assertAlmostEqual(dsc, 0.106583072)

        dsc = Metric.DSC(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            ref_instance_idx=1,
            pred_instance_idx=1,
        )
        print(dsc)
        self.assertAlmostEqual(dsc, 0.094117647)

        dsc = Metric.DSC(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            ref_instance_idx=2,
            pred_instance_idx=2,
        )
        print(dsc)
        self.assertAlmostEqual(dsc, 0.068376068)

        dsc = Metric.DSC(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            ref_instance_idx=1,
            pred_instance_idx=2,
        )
        print(dsc)
        self.assertAlmostEqual(dsc, 0.15384615)

        dsc = Metric.DSC(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            ref_instance_idx=2,
            pred_instance_idx=1,
        )
        print(dsc)
        self.assertEqual(dsc, 0.0)


class Test_ASSD(unittest.TestCase):
    def setUp(self) -> None:
        disable_citation_reminder()
        return super().setUp()

    def test_st_case_simple_identical(self):
        pred_arr, ref_arr = case_simple_identical()
        st = Metric.ASSD(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(st, 0.0)

    def test_st_case_simple_identical_idx(self):
        pred_arr, ref_arr = case_simple_identical()
        st = Metric.ASSD(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            ref_instance_idx=1,
            pred_instance_idx=1,
        )
        self.assertEqual(st, 0.0)

    def test_st_case_simple_nooverlap(self):
        pred_arr, ref_arr = case_simple_nooverlap()
        st = Metric.ASSD(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(st, 1.05)

    def test_st_case_simple_nooverlap_voxelspacing(self):
        pred_arr, ref_arr = case_simple_nooverlap()
        st = Metric.ASSD(
            reference_arr=ref_arr, prediction_arr=pred_arr, voxelspacing=(20.0, 20.0)
        )
        self.assertEqual(st, 21.0)

    def test_st_case_simple_overpredicted(self):
        pred_arr, ref_arr = case_simple_overpredicted()
        st = Metric.ASSD(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(st, 0.625)

    def test_st_case_simple_underpredicted(self):
        pred_arr, ref_arr = case_simple_underpredicted()
        st = Metric.ASSD(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(st, 0.625)


class Test_clDSC(unittest.TestCase):
    def setUp(self) -> None:
        disable_citation_reminder()
        return super().setUp()

    def test_st_case_simple_identical(self):
        pred_arr, ref_arr = case_simple_identical()
        st = Metric.clDSC(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(st, 1.0)

    def test_st_case_simple_identical_idx(self):
        pred_arr, ref_arr = case_simple_identical()
        st = Metric.clDSC(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            ref_instance_idx=1,
            pred_instance_idx=1,
        )
        self.assertEqual(st, 1.0)

    def test_st_case_simple_nooverlap(self):
        pred_arr, ref_arr = case_simple_nooverlap()
        st = Metric.clDSC(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(np.isnan(st), True)

    def test_st_case_simple_overpredicted(self):
        pred_arr, ref_arr = case_simple_overpredicted()
        st = Metric.clDSC(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(st, 1.0)

    def test_st_case_simple_underpredicted(self):
        pred_arr, ref_arr = case_simple_underpredicted()
        st = Metric.clDSC(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(st, 1.0)


class Test_RVAE(unittest.TestCase):
    # case_simple_nooverlap
    # case_simple_nooverlap
    # case_simple_overpredicted
    # case_simple_underpredicted

    def setUp(self) -> None:
        disable_citation_reminder()
        return super().setUp()

    def test_rvae_case_simple_identical(self):
        pred_arr, ref_arr = case_simple_identical()
        rvd = Metric.RVAE(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            ref_instance_idx=1,
            pred_instance_idx=1,
        )
        self.assertEqual(rvd, 0.0)

    def test_rvae_case_simple_identical_idx(self):
        pred_arr, ref_arr = case_simple_identical()
        rvd = Metric.RVAE(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(rvd, 0.0)

    def test_rvae_case_simple_nooverlap(self):
        pred_arr, ref_arr = case_simple_nooverlap()
        rvd = Metric.RVAE(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(rvd, 0.4)

    def test_rvae_case_simple_overpredicted(self):
        pred_arr, ref_arr = case_simple_overpredicted()
        rvd = Metric.RVAE(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(rvd, 1.5)

    def test_rvae_case_simple_underpredicted(self):
        pred_arr, ref_arr = case_simple_underpredicted()
        rvd = Metric.RVAE(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(rvd, 0.6)


class Test_CEDI(unittest.TestCase):
    # case_simple_nooverlap
    # case_simple_nooverlap
    # case_simple_overpredicted
    # case_simple_underpredicted

    def setUp(self) -> None:
        disable_citation_reminder()
        return super().setUp()

    def test_cedi_case_simple_identical(self):
        pred_arr, ref_arr = case_simple_identical()
        mv = Metric.CEDI(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            ref_instance_idx=1,
            pred_instance_idx=1,
        )
        self.assertEqual(mv, 0.0)

    def test_cedi_case_simple_identical_idx(self):
        pred_arr, ref_arr = case_simple_identical()
        mv = Metric.CEDI(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(mv, 0.0)

    def test_cedi_case_simple_shifted(self):
        pred_arr, ref_arr = case_simple_shifted()
        mv = Metric.CEDI(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(mv, 1.0)

    def test_cedi_case_simple_overpredicted(self):
        pred_arr, ref_arr = case_simple_overpredicted()
        mv = Metric.CEDI(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertAlmostEqual(mv, 0.22360679774997896)

    def test_cedi_case_simple_underpredicted(self):
        pred_arr, ref_arr = case_simple_underpredicted()
        mv = Metric.CEDI(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(mv, 0.22360679774997896)


class Test_HD(unittest.TestCase):
    # case_simple_nooverlap
    # case_simple_nooverlap
    # case_simple_overpredicted
    # case_simple_underpredicted

    def setUp(self) -> None:
        disable_citation_reminder()
        return super().setUp()

    def test_hd_case_simple_identical(self):
        pred_arr, ref_arr = case_simple_identical()
        mv = Metric.HD(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            ref_instance_idx=1,
            pred_instance_idx=1,
        )
        self.assertEqual(mv, 0.0)
        #
        mv = Metric.HD95(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            ref_instance_idx=1,
            pred_instance_idx=1,
        )
        self.assertEqual(mv, 0.0)

    def test_hd_case_simple_identical_idx(self):
        pred_arr, ref_arr = case_simple_identical()
        mv = Metric.HD(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(mv, 0.0)
        #
        mv = Metric.HD95(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(mv, 0.0)

    def test_hd_case_simple_shifted(self):
        pred_arr, ref_arr = case_simple_shifted()
        mv = Metric.HD(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(mv, 1.0)
        #
        mv = Metric.HD95(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(mv, 1.0)

    def test_hd_case_simple_nooverlap_voxelspacing(self):
        pred_arr, ref_arr = case_simple_nooverlap()
        st = Metric.HD(
            reference_arr=ref_arr, prediction_arr=pred_arr, voxelspacing=(20.0, 20.0)
        )
        self.assertEqual(st, 40.0)

    def test_hd_case_simple_overpredicted(self):
        pred_arr, ref_arr = case_simple_overpredicted()
        mv = Metric.HD(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(mv, 1.0)
        #
        mv = Metric.HD95(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(mv, 1.0)

    def test_hd_case_simple_underpredicted(self):
        pred_arr, ref_arr = case_simple_underpredicted()
        mv = Metric.HD(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(mv, 1.0)
        #
        mv = Metric.HD95(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(mv, 1.0)

    def test_hd_case_overlap_but_large_discrepancy(self):
        pred_arr, ref_arr = case_simple_overlap_but_large_discrepancy()
        mv = Metric.HD(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertAlmostEqual(mv, 2.82842712474619)
        #
        mv = Metric.HD95(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertAlmostEqual(mv, 2.473011636398349)


class Test_NSD(unittest.TestCase):
    # case_simple_nooverlap
    # case_simple_nooverlap
    # case_simple_overpredicted
    # case_simple_underpredicted

    def setUp(self) -> None:
        disable_citation_reminder()
        return super().setUp()

    def test_nsd_case_simple_identical(self):
        pred_arr, ref_arr = case_simple_identical()
        mv = Metric.NSD(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            ref_instance_idx=1,
            pred_instance_idx=1,
        )
        self.assertEqual(mv, 1.0)

    def test_nsd_case_simple_identical_idx(self):
        pred_arr, ref_arr = case_simple_identical()
        mv = Metric.NSD(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertEqual(mv, 1.0)

    def test_nsd_case_simple_underpredicted_thresholds(self):
        pred_arr, ref_arr = case_simple_underpredicted()
        mv = Metric.NSD(reference_arr=ref_arr, prediction_arr=pred_arr, threshold=0.5)
        self.assertEqual(mv, 0.375)
        #
        mv = Metric.NSD(reference_arr=ref_arr, prediction_arr=pred_arr, threshold=1)
        self.assertEqual(mv, 1.0)


class Test_NSD_DM(unittest.TestCase):
    # Expected values for the 2D/3D cases are taken from DeepMind's own tests:
    # https://github.com/google-deepmind/surface-distance/blob/master/surface_distance_test.py

    def setUp(self) -> None:
        disable_citation_reminder()
        return super().setUp()

    def test_nsd_dm_case_simple_identical(self):
        pred_arr, ref_arr = case_simple_identical()
        mv = Metric.NSD_DM(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            ref_instance_idx=1,
            pred_instance_idx=1,
            threshold=1.0,
        )
        self.assertEqual(mv, 1.0)

    def test_nsd_dm_case_simple_identical_idx(self):
        pred_arr, ref_arr = case_simple_identical()
        mv = Metric.NSD_DM(
            reference_arr=ref_arr, prediction_arr=pred_arr, threshold=1.0
        )
        self.assertEqual(mv, 1.0)

    def test_nsd_dm_deepmind_2d_two_pixels_2mm_away(self):
        ref_arr = np.zeros((128, 128), bool)
        pred_arr = np.zeros((128, 128), bool)
        ref_arr[50, 70] = 1
        pred_arr[50, 72] = 1
        mv = Metric.NSD_DM(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            voxelspacing=(2, 1),
            threshold=1,
        )
        self.assertAlmostEqual(mv, 0.5)

    def test_nsd_dm_deepmind_2d_two_squares_shifted_by_one_pixel(self):
        ref_arr = np.zeros((6, 6), bool)
        pred_arr = np.zeros((6, 6), bool)
        ref_arr[1:3, 1:3] = 1
        pred_arr[1:4, 1:3] = 1
        vertical, horizontal = 2.0, 1.0
        diag = 0.5 * np.sqrt(vertical**2 + horizontal**2)
        mv = Metric.NSD_DM(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            voxelspacing=(vertical, horizontal),
            threshold=1,
        )
        # Surfel lengths and distances as listed in DeepMind's test: only the bottom
        # edge of the prediction (2 diagonals + 1 horizontal) is 2mm away from the reference.
        total_ref = 4 * diag + 2 * horizontal + 2 * vertical
        total_pred = 4 * diag + 2 * horizontal + 4 * vertical
        not_overlapping = 2 * diag + horizontal
        expected = (total_ref + total_pred - not_overlapping) / (total_ref + total_pred)
        self.assertAlmostEqual(mv, expected)

    def test_nsd_dm_deepmind_3d_two_pixels_2mm_away(self):
        ref_arr = np.zeros((128, 128, 128), bool)
        pred_arr = np.zeros((128, 128, 128), bool)
        ref_arr[50, 60, 70] = 1
        pred_arr[50, 60, 72] = 1
        mv = Metric.NSD_DM(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            voxelspacing=(3, 2, 1),
            threshold=1,
        )
        self.assertAlmostEqual(mv, 0.5)

    def test_nsd_dm_deepmind_3d_two_cubes_shifted_by_one_pixel(self):
        ref_arr = np.zeros((100, 100, 100), bool)
        pred_arr = np.zeros((100, 100, 100), bool)
        ref_arr[0:50, :, :] = 1
        pred_arr[0:51, :, :] = 1
        mv = Metric.NSD_DM(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            voxelspacing=(2, 1, 1),
            threshold=1,
        )
        self.assertAlmostEqual(mv, 0.836, places=3)

    def test_nsd_dm_anisotropic_spacing_axis_order_matters(self):
        # The two pixels are 2 voxels apart along axis 1. With 1mm spacing on axis 1
        # half of the surfels are within 1mm; with 2mm spacing on axis 1 none are.
        ref_arr = np.zeros((16, 16), bool)
        pred_arr = np.zeros((16, 16), bool)
        ref_arr[8, 6] = 1
        pred_arr[8, 8] = 1
        mv = Metric.NSD_DM(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            voxelspacing=(2, 1),
            threshold=1,
        )
        self.assertAlmostEqual(mv, 0.5)
        mv = Metric.NSD_DM(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            voxelspacing=(1, 2),
            threshold=1,
        )
        self.assertAlmostEqual(mv, 0.0)

    def test_nsd_dm_tolerance_override(self):
        ref_arr = np.zeros((16, 16), bool)
        pred_arr = np.zeros((16, 16), bool)
        ref_arr[8, 6] = 1
        pred_arr[8, 8] = 1
        kwargs = dict(reference_arr=ref_arr, prediction_arr=pred_arr)
        self.assertAlmostEqual(Metric.NSD_DM(**kwargs, threshold=0.9), 0.0)
        self.assertAlmostEqual(Metric.NSD_DM(**kwargs, threshold=1.0), 0.5)
        self.assertAlmostEqual(Metric.NSD_DM(**kwargs, threshold=2.0), 1.0)

    def test_nsd_dm_default_tolerance_is_min_voxelspacing(self):
        ref_arr = np.zeros((16, 16), bool)
        pred_arr = np.zeros((16, 16), bool)
        ref_arr[8, 6] = 1
        pred_arr[8, 8] = 1
        default = Metric.NSD_DM(
            reference_arr=ref_arr, prediction_arr=pred_arr, voxelspacing=(2, 1)
        )
        explicit = Metric.NSD_DM(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            voxelspacing=(2, 1),
            threshold=1,
        )
        self.assertEqual(default, explicit)

    def test_nsd_dm_no_default_warning_for_explicit_or_spacing_threshold(self):
        pred_arr, ref_arr = case_simple_underpredicted()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # tolerance 0.5 from the spacing, and an explicit 0.5, are not defaults
            Metric.NSD_DM(
                reference_arr=ref_arr, prediction_arr=pred_arr, voxelspacing=(0.5, 1.0)
            )
            Metric.NSD_DM(
                reference_arr=ref_arr,
                prediction_arr=pred_arr,
                voxelspacing=(1.0, 1.0),
                threshold=0.5,
            )

    def test_nsd_dm_default_tolerance_without_voxelspacing_warns(self):
        pred_arr, ref_arr = case_simple_underpredicted()
        with self.assertWarns(UserWarning):
            default = Metric.NSD_DM(reference_arr=ref_arr, prediction_arr=pred_arr)
        explicit = Metric.NSD_DM(
            reference_arr=ref_arr,
            prediction_arr=pred_arr,
            voxelspacing=(1.0, 1.0),
            threshold=0.5,
        )
        self.assertEqual(default, explicit)

    def test_nsd_dm_rejects_unequal_shapes(self):
        # (2, 1) and (2, 2) would broadcast to the same shape without the check
        reference = np.ones((2, 1), bool)
        prediction = np.ones((2, 2), bool)
        with self.assertRaises(ValueError):
            Metric.NSD_DM(
                reference_arr=reference, prediction_arr=prediction, threshold=1.0
            )

    def test_nsd_dm_empty_masks(self):
        ref_arr = np.zeros((16, 16), bool)
        pred_arr = np.zeros((16, 16), bool)
        self.assertTrue(
            np.isnan(
                Metric.NSD_DM(
                    reference_arr=ref_arr, prediction_arr=pred_arr, threshold=1
                )
            )
        )
        ref_arr[8, 8] = 1
        self.assertEqual(
            Metric.NSD_DM(reference_arr=ref_arr, prediction_arr=pred_arr, threshold=1),
            0.0,
        )


# class Test_ST(unittest.TestCase):
#    def setUp(self) -> None:
#        disable_citation_reminder()
#        return super().setUp()

#    def test_st_case_simple_identical(self):
#
#        pred_arr, ref_arr = case_simple_identical()
#        st = Metric.ST(reference_arr=ref_arr, prediction_arr=pred_arr)
#        self.assertEqual(st, 0.0)

#    def test_st_case_simple_nooverlap(self):
#
#        pred_arr, ref_arr = case_simple_nooverlap()
#        st = Metric.ST(reference_arr=ref_arr, prediction_arr=pred_arr)
#        self.assertEqual(st, -0.4)
#
#    def test_st_case_simple_overpredicted(self):
#
#        pred_arr, ref_arr = case_simple_overpredicted()
#        st = Metric.ST(reference_arr=ref_arr, prediction_arr=pred_arr)
#        self.assertEqual(st, 0.5714285714285714)
#
#    def test_st_case_simple_underpredicted(self):
#
#        pred_arr, ref_arr = case_simple_underpredicted()
#        st = Metric.ST(reference_arr=ref_arr, prediction_arr=pred_arr)
#        self.assertEqual(st, 0.5714285714285714)
