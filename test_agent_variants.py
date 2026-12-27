"""Small deterministic tests. Run with python -m unittest test_agent_variants."""

import unittest
from unittest.mock import patch

import numpy as np

from base import Base
from pedantix import normalize
from AtoiniNya.agent_lab import Agent as V31
from AtoiniNya.agent_v4 import Agent as V4
from AtoiniNya.agent_v41 import Agent as V41
from AtoiniNya.agent_v44 import Agent as V44


def setup_agent(cls):
    a = cls.__new__(cls)
    a.prior = np.array([0.6, 0.4])
    a.initial_entropy = a.compute_entropy(a.prior)
    a.posterior = np.array([1., 0.])
    words = ["alpha", "école", "ecole", "delta", "omega", "zulu",
             "science", "terre", "mer", "sel", "air", "vie", "eau", "feu"]
    a.lemma_to_idx = {w: i for i, w in enumerate(words)}
    a.cluster_df = np.ones((len(words), 2))
    a.prepare_mmr()
    return a


def state(*tried):
    history = [{"answers": [{"word": w} for w in tried]}] if tried else []
    return {"title": [{"length": 7}], "history": history, "tokens": []}


class MixedTests(unittest.TestCase):
    def test_quota(self):
        for slots, expected in enumerate([0, 0, 1, 1, 1, 1, 2, 2, 2]):
            self.assertEqual(V44.split_exploitation(slots), (slots - expected, expected))

    def test_two_rankings_and_duplicates(self):
        a = setup_agent(V44)
        n = len(a.words)
        local = np.arange(n, dtype=float)
        cluster = local[::-1]
        with patch.object(V4, "exploitation_scores", return_value=local), \
             patch.object(V31, "exploitation_scores", return_value=cluster):
            picks = a.select_guesses(np.ones(n), np.ones(n), state("ECOLE"), 10)
        eligible = [w for w in a.words if normalize(w) != "ecole"]
        self.assertEqual(picks[:6], eligible[::-1][:6])
        self.assertEqual(picks[6:8], eligible[:2])
        self.assertEqual(len(set(map(normalize, picks))), 10)
        self.assertNotIn("ecole", list(map(normalize, picks)))

    def test_exploration_stays_the_same(self):
        a = setup_agent(V44)
        a.posterior = a.prior
        a.query_weights = {}
        scores = np.arange(len(a.words), dtype=float)
        args = scores, scores, state(), 10
        self.assertEqual(a.select_guesses(*args), V4.select_guesses(a, *args))


class PassageTests(unittest.TestCase):
    def setUp(self):
        a = self.agent = setup_agent(V41)
        a.base = Base([
            {"pageid": 13, "text": "physique"},
            {"pageid": 13, "text": "physique invisible"},
            {"pageid": 28, "text": "biographie"},
            {"pageid": 28, "text": "physique Feynman Feynman"},
            {"pageid": 75, "text": "botanique plante"},
        ])
        a.clusters = {13: 0, 28: 1}
        a.build_retrieval_index()
        a.base._set_hidden(13)
        a.new_game()
        a.query_weights = {"physique": 1.0, "plante": -1}

    def test_hidden_page_and_new_game(self):
        a = self.agent
        rows, weights = a.retrieve_passages()
        self.assertEqual(list(rows), [3])
        self.assertAlmostEqual(sum(weights), 1.0)
        a.base._set_hidden(28)
        a.new_game()
        self.assertFalse(a.query_weights)
        a.query_weights = {"physique": 1.0}
        self.assertEqual(set(a.retrieve_passages()[0]), {0, 1})

    def test_surface_word_and_fallback(self):
        a = self.agent
        a.posterior = np.array([0., 1.])
        n = len(a.words)
        picks = a.select_guesses(np.ones(n), np.ones(n), state("physique"), 10)
        self.assertNotIn("feynman", a.lemma_to_idx)
        self.assertEqual(picks[0], "feynman")
        self.assertEqual(len(set(map(normalize, picks))), 10)
        self.assertNotIn("invisible", picks)
        self.assertNotIn("physique", picks)

    def test_unclustered_and_empty_queries(self):
        a = self.agent
        a.query_weights = {"plante": 0.7}
        self.assertEqual(list(a.retrieve_passages()[0]), [4])
        for weights in ({}, {"physique": -1}, {"unknown": 1}):
            a.query_weights = weights
            self.assertEqual(a.retrieve_passages(), ([], []))
