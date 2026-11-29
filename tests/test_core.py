import unittest
import numpy as np
import torch
from otdr_dualview.views import make_images, VIEWS
from otdr_dualview.model import fit_state, score_features, without_class
from otdr_dualview.metrics import closed_metrics, open_metrics


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_transform_affine_invariance_and_constant_input(self):
        traces = np.random.default_rng(4).normal(size=(2, 4096)).astype(np.float32)
        for view in VIEWS:
            a = make_images(traces, view)
            b = make_images(traces * 2 + 3, view)
            self.assertEqual(a.shape, (2, 3, 168, 168))
            torch.testing.assert_close(a, b, atol=5e-5, rtol=5e-5)
            self.assertTrue(torch.isfinite(make_images(np.zeros((1, 4096)), view)).all())
        with self.assertRaises(ValueError):
            make_images(np.zeros((1, 1024)), "reshape64")

    def test_scores_against_explicit_projection_and_dot_distance(self):
        torch.manual_seed(20)
        features = {v: torch.nn.functional.normalize(torch.randn(2, 144, 384), dim=-1).half().float() for v in VIEWS}
        state = {"classes": [1, 5], "views": {}}
        for v in VIEWS:
            state["views"][v] = []
            for c in range(2):
                basis = torch.zeros(384, 3)
                basis[:3] = torch.eye(3)
                obj = {"mean": torch.full((384,), c * .01), "basis": basis}
                if v == "reshape64":
                    obj.update(memory=features[v][c].half(), memory_scale=torch.tensor(.5))
                state["views"][v].append(obj)
        result = score_features(features, state)
        pca, memories = [], []
        for v in VIEWS:
            scores = []
            for obj in state["views"][v]:
                centered = features[v] - obj["mean"]
                residual = centered - (centered @ obj["basis"]) @ obj["basis"].T
                scores.append(residual.norm(dim=-1).mean(1))
                if v == "reshape64":
                    similarity = features[v].half() @ obj["memory"].T
                    distance = (2 - 2 * similarity.float()).clamp_min(0).sqrt()
                    memories.append(distance.min(-1).values.mean(1) / .5)
            pca.append(torch.stack(scores, dim=1))
        expected = (2 * pca[0] + pca[1]) / 3
        torch.testing.assert_close(result["class_scores"], expected, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(result["memory_class_scores"], torch.stack(memories, 1))
        self.assertTrue(set(result["prediction"].tolist()) <= {1, 5})
        self.assertFalse(result["class_scores"].requires_grad)

    def test_fit_is_repeatable_and_heldout_states_are_removed(self):
        torch.manual_seed(1)
        features = {v: torch.nn.functional.normalize(torch.randn(2, 144, 384), dim=-1).half().float() for v in VIEWS}
        first = fit_state(features, np.array([0, 5]), seed=0, k=1)
        second = fit_state(features, np.array([0, 5]), seed=0, k=1)
        for v in VIEWS:
            for a, b in zip(first["views"][v], second["views"][v]):
                torch.testing.assert_close(a["basis"], b["basis"], atol=0, rtol=0)
        heldout = without_class(first, 0)
        self.assertEqual(heldout["classes"], [5])
        self.assertEqual(first["classes"], [0, 5])
        self.assertEqual(score_features(features, heldout)["prediction"].tolist(), [5, 5])
        with self.assertRaises(ValueError):
            fit_state(features, np.array([0, 0]), k=1)

    def test_known_metrics_and_perfect_unknown_ranking(self):
        y = np.tile(np.arange(6), 2)
        score = np.full((12, 6), 10., dtype=np.float32)
        score[np.arange(12), y] = 0
        self.assertEqual(closed_metrics(y, y)["macro_f1"], 1.)
        result = open_metrics(y, score, score, unknown_class=0)
        self.assertEqual(result["auroc"], 1.)
        self.assertEqual(result["aupr"], 1.)
        self.assertEqual(result["fpr95"], 0.)
        self.assertEqual(result["known_macro_f1"], 1.)
        self.assertEqual(result["oscr_threshold_order"], 1.)


if __name__ == "__main__":
    unittest.main()
