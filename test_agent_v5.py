"""Quick checks. Run with python -m unittest test_agent_v5.

Uses the UMONS Défi 3 Base class, normalize() and synthetic test data.
Tests prepared with assistance from ChatGPT and Codex."""
import unittest
from collections import defaultdict
from unittest.mock import patch

import numpy as np

from AtoiniNya.agent_v5 import Agent, PassageIndex, TopicModel, binary_entropy, entropy
from AtoiniNya.agent_v5 import feedback_weights, fuse_rankings, pool_passages, title_windows
from base import Base
from pedantix import normalize


class Checks(unittest.TestCase):
    def test_entropy_boundaries(self):
        np.testing.assert_allclose(binary_entropy(np.array([0., .5, 1.])), [0, 1, 0])
        self.assertAlmostEqual(entropy(np.array([1., 1.])), 1.0)

    def test_feedback_and_replay(self):
        hints = defaultdict(dict)
        state = {"history": [], "tokens": [{}]}
        for word, level in [("guerre", "chaud"), ("militaire", "brûlant")]:
            state["history"].append({"answers": [{"word": word, "result": "proche"}]})
            state["tokens"][0]["near"] = {"word": word, "level": level}
            weights = feedback_weights(state, hints)
        self.assertAlmostEqual(sum(weights.values()), 0.8)
        self.assertAlmostEqual(weights["guerre"], .8 * .5 / 1.3)
        self.assertEqual(weights, feedback_weights(state, hints))
        state["tokens"][0] = {"text": "soldat"}
        state["history"].append({"answers": [
            {"word": "soldat", "result": "exact"},
            {"word": "île", "result": "même lemme"},
            {"word": "terre", "result": "rien"}]})
        self.assertEqual(feedback_weights(state, hints), {"soldat": 1, "île": 1, "terre": -1})

    def test_evidence_signs(self):
        m = TopicModel.__new__(TopicModel)
        m.prior = np.array([.5, .5])
        m.index = {"guerre": 0}
        m.likelihood = np.array([[.8, .2]])
        m.word_entropy = binary_entropy(m.likelihood)
        for weight, prob in [(0, .5), (.5, 2 / 3), (1, .8), (-1, .2)]:
            p, _, gain = m.update({"guerre": weight})
            np.testing.assert_allclose(p, [prob, 1 - prob])
            self.assertTrue(np.all(gain >= 0))

    def test_positive_top_three(self):
        pages = np.array([18, 5, 5, 8, 18, 5, 5, 18, 7])
        scores = np.array([0.5, 0.4, 0.7, 0.9, 0, 0.8, 0.1, 0.5, 0])
        ids, means, rows = pool_passages(pages, scores)
        np.testing.assert_array_equal(ids, [5, 8, 18])
        np.testing.assert_allclose(means, [1.9 / 3, 0.9, 0.5])
        np.testing.assert_array_equal(rows, [[5, 2, 1], [3, -1, -1], [0, 7, -1]])

    def test_rank_fusion(self):
        self.assertEqual(fuse_rankings([[], []]), [])
        results = fuse_rankings([[10, 30, 30], [20, 30]])
        self.assertEqual([p for p, _ in results], [30, 10, 20])
        weights = dict(results)
        self.assertAlmostEqual(sum(weights.values()), 1)
        self.assertAlmostEqual(weights[30] / weights[10], (2 / 62) / (1 / 61))

    def test_title_order_and_anchor(self):
        self.assertIn(("Richard", "Feynman"), list(title_windows("de Richard Feynman", (7, 7))))
        self.assertIn(("Bateau", "vapeur"), list(title_windows("Bateau à vapeur", ("bateau", 6))))
        self.assertIn(("Émile", "Zola"), list(title_windows("Émile Zola", ("emile", 4))))
        self.assertEqual(list(title_windows("Paris Lyon", ("lyon", 5))), [])
        self.assertEqual(list(title_windows("Paris 1901", (5, 4))), [])

    def test_mask_and_reset(self):
        a = Agent.__new__(Agent)
        a.base = Base([
            {"pageid": 13, "text": "physique 1920 secret"},
            {"pageid": 13, "text": "physique invisible"},
            {"pageid": 28, "text": "biographie"},
            {"pageid": 28, "text": "physique 1920 Feynman Feynman"},
            {"pageid": 75, "text": "botanique plante"},
        ])
        a.topics = TopicModel.__new__(TopicModel)
        a.topics.pages = np.array([13, 28])
        a.passages = PassageIndex(a.base, {13: 0, 28: 1})
        a.base._set_hidden(13)
        a.new_game()
        self.assertEqual(list(a.page_visible), [False, True])
        cosine = a.passages.cosine({"physique": 1, "plante": -1}, a.visible)
        pages, evidence = a.passages.rank_pages(cosine, np.array([.5, .5]), 100)
        self.assertEqual(list(pages), [28])
        self.assertEqual(list(evidence[28]), [3])
        s = {"title": [{"length": 7}], "tokens": [{"text": "1920"}]}
        self.assertIn("feynman", a.title_ranking(s, cosine, set()))
        self.assertNotIn(0, a.window_cache)
        self.assertNotIn("feynman", a.title_ranking(s, cosine, {"feynman"}))
        a.base._set_hidden(28)
        a.new_game()
        self.assertFalse(a.window_cache)
        self.assertEqual(list(a.page_visible), [True, False])
        self.assertEqual(list(a.visible), [True, True, False, False, True])

    def test_budget_and_normalization(self):
        a = Agent.__new__(Agent)
        a.topics = m = TopicModel.__new__(TopicModel)
        m.words = [
            "école", "ecole", "guerre", "terre", "planète", "sciences", "balle", "oiseau",
            "rouge", "fleur", "delta", "voiture", "navire", "sport", "musée",
        ]
        m.index = {w: i for i, w in enumerate(m.words)}
        m.variants = defaultdict(list)
        for i, w in enumerate(m.words):
            m.variants[normalize(w)].append(i)
        m.lengths = np.array(list(map(len, m.words)))
        m.profiles = np.ones((len(m.words), 2)) / np.sqrt(2)
        m.initial_entropy = 1.
        a.hints = defaultdict(dict)
        a.passages = PassageIndex.__new__(PassageIndex)
        a.visible = np.ones(3, bool)
        s = {
            "history": [{"answers": [{"word": "Ecole", "result": "rien"}]}],
            "title": [{"length": 7}],
            "tokens": [],
        }
        update = np.array([1., 0.]), np.ones(15), np.ones(15)
        local = ["Pierre", "école", "bleu", "brun", "guerre", "art"]
        titles = ["pierre", "marie", "curie", "louis"]
        with (
            patch.object(m, "update", return_value=update),
            patch.object(a.passages, "cosine", return_value=np.zeros(3)),
            patch.object(a, "title_ranking", return_value=titles),
            patch.object(a, "retrieval_ranking", return_value=local),
        ):
            guesses = a.next_guesses(s, 10)
            self.assertEqual(guesses[:6], ["pierre", "marie", "curie", "bleu", "brun", "guerre"])
            self.assertEqual(len(set(map(normalize, guesses))), 10)
            self.assertNotIn("ecole", list(map(normalize, guesses)))
            self.assertEqual(a.next_guesses(s, 0), [])
            self.assertEqual(a.next_guesses(dict(s, over=True), 10), [])
            self.assertEqual(len(a.next_guesses(s, 2)), 2)


if __name__ == "__main__":
    unittest.main()
