# Call 'python -m unittest' on this folder
# coverage run -m unittest
# coverage report
# coverage html
import unittest

import numpy as np

from panoptica.utils.citation_reminder import disable_citation_reminder
from panoptica.metrics import Metric
from panoptica.panoptica_result import (
    MetricCouldNotBeComputedException,
    PanopticaResult,
)
from panoptica.utils.edge_case_handling import EdgeCaseHandler, EdgeCaseResult


class Test_Panoptica_Results(unittest.TestCase):
    def setUp(self) -> None:
        disable_citation_reminder()
        return super().setUp()

    def test_simple_evaluation(self):
        c = PanopticaResult(
            prediction_arr=None,
            reference_arr=None,
            n_ref_instances=2,
            n_pred_instances=5,
            tp=0,
            list_metrics={Metric.IOU: []},
            global_metrics=[Metric.DSC],
            edge_case_handler=EdgeCaseHandler(),
        )
        c.calculate_all(print_errors=True)
        print(c)

        self.assertEqual(c.tp, 0)
        self.assertEqual(c.fp, 5)
        self.assertEqual(c.fn, 2)
        self.assertEqual(c.rq, 0.0)
        self.assertEqual(c.pq, 0.0)

    def test_simple_tp_fp(self):
        for n_ref in range(1, 10):
            for n_pred in range(1, 10):
                for tp in range(1, n_ref):
                    c = PanopticaResult(
                        prediction_arr=None,
                        reference_arr=None,
                        n_ref_instances=n_ref,
                        n_pred_instances=n_pred,
                        tp=tp,
                        list_metrics={Metric.IOU: []},
                        edge_case_handler=EdgeCaseHandler(),
                    )
                    c.calculate_all(print_errors=False)
                    print(c)

                    self.assertEqual(c.tp, tp)
                    self.assertEqual(c.fp, n_pred - tp)
                    self.assertEqual(c.fn, n_ref - tp)

    def test_std_edge_case(self):
        for ecr in EdgeCaseResult:
            c = PanopticaResult(
                prediction_arr=None,
                reference_arr=None,
                n_ref_instances=2,
                n_pred_instances=5,
                tp=0,
                list_metrics={Metric.IOU: []},
                edge_case_handler=EdgeCaseHandler(empty_list_std=ecr),
            )
            c.calculate_all(print_errors=True)
            print(c)

            if c.sq_std is None:
                self.assertTrue(ecr.value is None)
            elif np.isnan(c.sq_std):
                self.assertTrue(np.isnan(ecr.value))
            else:
                self.assertEqual(c.sq_std, ecr.value)

    def test_existing_metrics(self):
        from itertools import chain, combinations

        def powerset(iterable):
            s = list(iterable)
            return list(
                chain.from_iterable(combinations(s, r) for r in range(len(s) + 1))
            )

        metrics_list = [m for m in Metric]
        power_set = powerset(metrics_list)  # [Metric.DSC, Metric.IOU, Metric.ASSD])
        for m in power_set[1:]:
            list_metrics: dict = {}
            for me in m:
                list_metrics[me] = [1.0]
            print(list(list_metrics.keys()))

            c = PanopticaResult(
                prediction_arr=None,
                reference_arr=None,
                n_ref_instances=2,
                n_pred_instances=5,
                tp=1,
                list_metrics=list_metrics,
                edge_case_handler=EdgeCaseHandler(),
            )
            c.calculate_all(print_errors=True)
            print(c)

            if Metric.DSC in list_metrics:
                self.assertEqual(c.sq_dsc, 1.0)
                self.assertEqual(c.sq_dsc_std, 0.0)
            else:
                with self.assertRaises(MetricCouldNotBeComputedException):
                    _ = c.sq_dsc
                with self.assertRaises(MetricCouldNotBeComputedException):
                    _ = c.sq_dsc_std
            #
            if Metric.IOU in list_metrics:
                self.assertEqual(c.sq, 1.0)
                self.assertEqual(c.sq_std, 0.0)
            else:
                with self.assertRaises(MetricCouldNotBeComputedException):
                    _ = c.sq
                with self.assertRaises(MetricCouldNotBeComputedException):
                    _ = c.sq_std
            #
            if Metric.ASSD in list_metrics:
                self.assertEqual(c.sq_assd, 1.0)
                self.assertEqual(c.sq_assd_std, 0.0)
            else:
                with self.assertRaises(MetricCouldNotBeComputedException):
                    _ = c.sq_assd
                with self.assertRaises(MetricCouldNotBeComputedException):
                    _ = c.sq_assd_std
            #
            if Metric.RVD in list_metrics:
                self.assertEqual(c.sq_rvd, 1.0)
                self.assertEqual(c.sq_rvd_std, 0.0)
            else:
                with self.assertRaises(MetricCouldNotBeComputedException):
                    _ = c.sq_rvd
                with self.assertRaises(MetricCouldNotBeComputedException):
                    _ = c.sq_rvd_std
            #
            if Metric.RVAE in list_metrics:
                self.assertEqual(c.sq_rvae, 1.0)
                self.assertEqual(c.sq_rvae_std, 0.0)
            else:
                with self.assertRaises(MetricCouldNotBeComputedException):
                    _ = c.sq_rvae
                with self.assertRaises(MetricCouldNotBeComputedException):
                    _ = c.sq_rvae_std

    def test_instance_metric_members_autogenerated(self):
        # Guards the _INSTANCE_METRIC_SPECS table: every metric gets sq + sq_std, and
        # pq exists only for the unit-interval overlap metrics (IOU/DSC/clDSC).
        result = PanopticaResult(
            prediction_arr=None,
            reference_arr=None,
            n_ref_instances=1,
            n_pred_instances=1,
            tp=1,
            list_metrics={m: [1.0] for m in Metric},
            global_metrics=[],
            edge_case_handler=EdgeCaseHandler(),
        )
        keys = set(result.evaluation_metrics.keys())
        pq_metrics = {Metric.IOU, Metric.DSC, Metric.clDSC}
        for m in Metric:
            self.assertIn(m.get_result_key("sq"), keys)
            self.assertIn(m.get_result_key("sq", is_std=True), keys)
            pq_key = m.get_result_key("pq")
            if m in pq_metrics:
                self.assertIn(pq_key, keys)
            else:
                self.assertNotIn(pq_key, keys)

    def test_to_dict_individual_instances(self):
        result = PanopticaResult(
            prediction_arr=None,
            reference_arr=None,
            n_ref_instances=2,
            n_pred_instances=2,
            tp=2,
            list_metrics={Metric.IOU: [0.8, 0.9], Metric.DSC: [0.85, 0.95]},
            edge_case_handler=EdgeCaseHandler(),
        )
        result.calculate_all(print_errors=False)

        result_dict = result.to_dict(output_individual_instance_metrics=True)

        # Single root dict with reference_instances nested.
        self.assertIsInstance(result_dict, dict)
        self.assertIn("reference_instances", result_dict)
        instances = result_dict["reference_instances"]
        self.assertEqual(len(instances), 2)

        # Master-level metrics live at the root.
        self.assertIn("tp", result_dict)
        self.assertIn("sq", result_dict)
        self.assertIn("sq_std", result_dict)
        self.assertEqual(result_dict["tp"], 2)
        # is_matched is a per-instance flag; master does not carry it.
        self.assertNotIn("is_matched", result_dict)

        inst_0_dict, inst_1_dict = instances[0], instances[1]
        self.assertIn("sq", inst_0_dict)
        self.assertIn("sq_dsc", inst_0_dict)
        self.assertNotIn("tp", inst_0_dict)
        self.assertNotIn("sq_std", inst_0_dict)
        self.assertNotIn("fp", inst_0_dict)
        # `reference_instances` should not be nested inside its own rows.
        self.assertNotIn("reference_instances", inst_0_dict)

        self.assertEqual(inst_0_dict["sq"], 0.8)
        self.assertEqual(inst_1_dict["sq"], 0.9)
        self.assertEqual(inst_0_dict["sq_dsc"], 0.85)
        self.assertEqual(inst_1_dict["sq_dsc"], 0.95)

        # Both instances were matched (tp=2, n_ref=2).
        self.assertEqual(inst_0_dict["is_matched"], 1)
        self.assertEqual(inst_1_dict["is_matched"], 1)

    def test_to_dict_matched_first_then_unmatched(self):
        # tp=1 matched, plus one unmatched (FN) reference instance.
        result = PanopticaResult(
            prediction_arr=None,
            reference_arr=None,
            n_ref_instances=2,
            n_pred_instances=1,
            tp=1,
            list_metrics={Metric.IOU: [0.8], Metric.DSC: [0.85]},
            edge_case_handler=EdgeCaseHandler(),
            instance_voxel_count_matched_ref=[111],
            instance_volume_matched_ref=[1.11],
            instance_voxel_count_unmatched_ref=[222],
            instance_volume_unmatched_ref=[2.22],
        )
        result.calculate_all(print_errors=False)

        rows = result.to_dict(output_individual_instance_metrics=True)[
            "reference_instances"
        ]
        n_matched, n_unmatched = 1, 1
        self.assertEqual(len(rows), n_matched + n_unmatched)
        # Matched first, unmatched after.
        self.assertEqual([r["is_matched"] for r in rows[:n_matched]], [1] * n_matched)
        self.assertEqual([r["is_matched"] for r in rows[n_matched:]], [0] * n_unmatched)
        # Matched rows carry sq metrics; unmatched rows do not.
        self.assertIn("sq", rows[0])
        self.assertNotIn("sq", rows[1])
        # Voxel/volume present on both, drawn from the right list.
        self.assertEqual(rows[0]["voxel_count"], 111)
        self.assertEqual(rows[1]["voxel_count"], 222)

    def test_recall_by_volume(self):
        # matched (TP) ref volumes 100, 500; unmatched (FN) ref volume 200.
        result = PanopticaResult(
            prediction_arr=None,
            reference_arr=None,
            n_ref_instances=3,
            n_pred_instances=2,
            tp=2,
            list_metrics={Metric.IOU: [0.8, 0.9]},
            edge_case_handler=EdgeCaseHandler(),
            instance_volume_matched_ref=[100.0, 500.0],
            instance_voxel_count_matched_ref=[100, 500],
            instance_volume_unmatched_ref=[200.0],
            instance_voxel_count_unmatched_ref=[200],
        )
        result.calculate_all(print_errors=False)

        # thresholds [160, 271, 451] -> 4 bins (rec_q0..rec_q3).
        rec = result.recall_by_volume([160, 271, 451])
        self.assertEqual(rec["rec_q0"], 1.0)  # vol 100 (<160), matched
        self.assertEqual(rec["rec_q1"], 0.0)  # vol 200 ([160,271)), missed
        self.assertTrue(np.isnan(rec["rec_q2"]))  # [271,451): empty bin
        self.assertEqual(rec["rec_q3"], 1.0)  # vol 500 (>=451), matched
        # voxel_count binning gives the same here (unit voxel spacing)
        rec_vox = result.recall_by_volume([160, 271, 451], volume="voxel_count")
        self.assertEqual(rec_vox["rec_q0"], 1.0)
        with self.assertRaises(ValueError):
            result.recall_by_volume([100], volume="bogus")

    def test_row_keys_are_either_master_or_remappable(self):
        """Guard: every row-local key must round-trip to a master key
        (directly or via ROW_KEY_TO_MASTER_KEY), otherwise file backends
        silently drop it. `is_matched` is the documented row-only exception."""
        result = PanopticaResult(
            prediction_arr=None,
            reference_arr=None,
            n_ref_instances=2,
            n_pred_instances=1,
            tp=1,
            list_metrics={Metric.IOU: [0.8], Metric.DSC: [0.85]},
            edge_case_handler=EdgeCaseHandler(),
            instance_voxel_count_matched_ref=[111],
            instance_volume_matched_ref=[1.11],
            instance_voxel_count_unmatched_ref=[222],
            instance_volume_unmatched_ref=[2.22],
        )
        result.calculate_all(print_errors=False)

        result_dict = result.to_dict(output_individual_instance_metrics=True)
        rows = result_dict.pop("reference_instances")
        master_keys = set(result_dict.keys())
        remap = PanopticaResult.ROW_KEY_TO_MASTER_KEY
        ROW_ONLY_ALLOWED = {"is_matched"}
        for row in rows:
            for k in row:
                normalized = remap.get(k, k)
                self.assertTrue(
                    normalized in master_keys or k in ROW_ONLY_ALLOWED,
                    f"row key {k!r} (remapped to {normalized!r}) is neither a master "
                    f"key nor a recognised row-only field — backends will silently drop it",
                )
