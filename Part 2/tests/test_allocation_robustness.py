"""Controlled dataset ordering and leak-free workload interactions."""
from collections import Counter
from types import SimpleNamespace
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from emergency_response.learning.allocation.learner import AllocationQ
from emergency_response.learning.allocation.policy import action_features
from experiments.allocation.robustness import mixed_order, WORKLOADS
from experiments.allocation.final_study import read_config, ROAD_CONFIG, SOLVER
from experiments.late_admission.common import save_json


class WorkloadTests(unittest.TestCase):
    def test_interleaving_and_paired_ids(self):
        """The mixed-workload sequence interleaves demand levels and pairs the intended seed and day indices."""
        groups = {(seed, w):[(seed, i, w) for i in range(24)]
                  for seed in range(4) for w in WORKLOADS}
        days = mixed_order(groups)
        self.assertEqual(len(set(days)),96)
        self.assertEqual(Counter(d[2] for d in days),{w:24 for w in WORKLOADS})
        for i in range(0,96,4):
            self.assertEqual(set(d[2] for d in days[i:i+4]),set(WORKLOADS))
        self.assertEqual([(s,i) for s,i,_ in days], [(s,i) for s in range(4) for i in range(24)])

    def test_workload_features_extend_original_and_ignore_future(self):
        """The workload-aware model preserves the original features and ignores unreleased calls."""
        responders = (SimpleNamespace(can_dispatch=True,on_duty=True),
                      SimpleNamespace(can_dispatch=False,on_duty=True),
                      SimpleNamespace(can_dispatch=False,on_duty=False))
        def view(time):
            return SimpleNamespace(status="completed",incident=SimpleNamespace(timestamp=time,priority="Low"))
        snapshot = SimpleNamespace(responders=responders, time=1000, incidents=(view(400),view(900),view(1000)))
        metrics={"strict": (40,100,1.,.5), "spatial":(70,280,1.,.25)}
        original=action_features(snapshot,metrics,{},shared=True)
        extended=action_features(snapshot,metrics,{},shared=True,workload_aware=True)
        self.assertEqual(extended["strict"],original["strict"]+(0.,0.,0.))
        for actual, expected in zip(extended["spatial"][10:],(.25,.02,.05)):
            self.assertAlmostEqual(actual,expected)
        snapshot.incidents += (view(1001),)
        self.assertEqual(extended,action_features(snapshot,metrics,{},shared=True,workload_aware=True))
        self.assertEqual(AllocationQ(shared=True).feature_version,"allocation-v2")
        self.assertEqual(AllocationQ(shared=True,workload_aware=True).feature_version,"allocation-v3")
        with self.assertRaises(ValueError):
            AllocationQ((0.,)*10,shared=True,workload_aware=True)

    def test_checkpoint_loading_requires_matching_schema(self):
        """Reject an allocation checkpoint when its feature schema does not match the learner."""
        with TemporaryDirectory() as work:
            root=Path(work)
            learner=AllocationQ(shared=True,workload_aware=True)
            data={"weights":learner.weights, "feature_names":learner.feature_names,
                  "feature_version":learner.feature_version, "mode":"workload-learned",
                  "routing":ROAD_CONFIG, "solver":SOLVER, "alpha":learner.alpha, "gamma":learner.gamma}
            path=root/"models"/"learned-shared-aware-test.json"
            save_json(path,data)
            self.assertEqual(read_config(root,path.stem)[2],learner.weights)
            save_json(path,{**data,"feature_version":"allocation-v2"})
            with self.assertRaises(ValueError):
                read_config(root,path.stem)
