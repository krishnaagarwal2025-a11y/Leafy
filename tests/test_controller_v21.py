import unittest
from copy import deepcopy

from leafy.v2.controller_v21 import apply, assess, retrieval
from leafy.v2.calibrate_v21 import fit, metrics


def sample():
    model = dict(confidence=.999, predicted_label="rust")
    return dict(version="v2", tta=True,
                models=dict(convnext_tiny=model.copy(), efficientnet_b3=model.copy()),
                ood=dict(is_ood=False, severity="none"),
                ood_thresholds=dict(clip_sim_threshold=.92, clip_sim_median=.96),
                decision=dict(initial="rust", final="", action="defer", rechecked=True),
                evidence=dict(entropy_norm=.01, js_div=.001, trust=[.99, .99]),
                neighbors=[dict(label="scab" if i < 3 else "rust",
                                blob_sha=str(i), similarity=.95) for i in range(5)])


class TestController(unittest.TestCase):
    profile = dict(cutoff=.08, allow_revision=True)

    def test_mixed_retrieval_does_not_veto(self):
        result = sample()
        original = deepcopy(result)
        self.assertEqual(apply(result, self.profile)["decision"]["final"], "rust")
        self.assertEqual(result, original)

    def test_strong_conflict_and_ood(self):
        result = sample()
        for h in result["neighbors"]:
            h.update(label="scab", similarity=.99)
        self.assertEqual(assess(result)["gate"], "strong_neighbor_conflict")
        for h in result["neighbors"]:
            h.update(similarity=.6)
        self.assertEqual(apply(result, self.profile)["decision"]["action"], "defer")

    def test_duplicates_and_invalid_hits(self):
        result = sample()
        result["neighbors"] = [result["neighbors"][0]] * 4 + [
            dict(label="rust", similarity=float("nan"), blob_sha="bad")]
        self.assertEqual(retrieval(result)["unique"], 1)
        self.assertEqual(apply(result, self.profile)["decision"]["final"], "")

    def test_revision_requires_validation_and_weak_primary(self):
        result = sample()
        for h in result["neighbors"]:
            h.update(label="scab", similarity=.99)
        result["models"]["efficientnet_b3"]["predicted_label"] = "scab"
        self.assertEqual(apply(result, self.profile)["decision"]["action"], "defer")
        result["models"]["convnext_tiny"]["confidence"] = .55
        self.assertEqual(apply(result, self.profile)["decision"]["action"], "revise")
        case = dict(assess(result), truth="scab", baseline="")
        self.assertFalse(fit([case])["allow_revision"])
        self.assertTrue(fit([case]*5)["allow_revision"])
        self.assertFalse(fit([case]*5 + [dict(case, truth="rust")])["allow_revision"])
        result["ood"]["is_ood"] = True
        self.assertEqual(apply(result, self.profile)["decision"]["action"], "defer")

    def test_no_new_error_and_ties(self):
        case = dict(assess(sample()), truth="rust", baseline="", risk=.03)
        bad = dict(case, truth="healthy", risk=.04)
        self.assertEqual(fit([case, bad])["cutoff"], .04)
        self.assertEqual(metrics([case], ["scab"])["harmful_revisions"], 1)
        self.assertIsNone(metrics([case], [""])["accepted_accuracy"])

    def test_single_view_rejected(self):
        with self.assertRaises(ValueError):
            assess(dict(sample(), tta=False))
