"""Run with python -m unittest test_agent_v4. No course models or data needed."""

from collections import Counter
import unittest

import numpy as np
from scipy.sparse import isspmatrix_csr

from AtoiniNya.agent_v4 import Agent
from base import Base


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        # Skip spaCy and clustering. Use deliberately unordered IDs and columns.
        a = self.agent = Agent.__new__(Agent)
        a.articles = {
            90: {"science", "radium"},
            10: {"science", "atome"},
            55: {"plante"},
            27: {"science"},
        }
        a.lemma_to_idx = {"radium": 0, "science": 1, "plante": 2, "atome": 3}
        a.df = Counter(w for words in a.articles.values() for w in words)
        a.base = Base([{"pageid": p} for p in a.articles])
        a.clusters = {90: 1, 10: 0, 55: 1, 27: 0}
        a.prior = np.array([0.2, 0.8])
        a.words = sorted(a.lemma_to_idx)
        a.order = [a.lemma_to_idx[w] for w in a.words]
        a.lengths = np.array(list(map(len, a.words)))
        a.LEVELS = {"chaud": 0.5, "brûlant": 0.8}
        a.BETA = 0.25
        a.build_retrieval_index()
        a.base._set_hidden(27)
        a.new_game()

    def test_sparse_index_and_column_alignment(self):
        a = self.agent
        self.assertTrue(isspmatrix_csr(a.tfidf))
        self.assertEqual(a.pageids, [10, 27, 55, 90])
        np.testing.assert_array_equal(a.presence[0].toarray(), [[0, 1, 0, 1]])
        np.testing.assert_allclose(a.idf, np.log([4, 4 / 3, 4, 4]))
        np.testing.assert_allclose(a.tfidf.power(2).sum(axis=1), np.ones((4, 1)))

    def test_feedback_and_query(self):
        a = self.agent
        state = {"history": [], "tokens": [{}]}
        for word, level in [("science", "chaud"), ("radium", "brûlant")]:
            state["history"].append({"answers": [{"word": word, "result": "proche"}]})
            state["tokens"][0]["near"] = {"word": word, "level": level}
            a.feedback_weights(state)
        state["history"].append({"answers": [
            {"word": "atome", "result": "même lemme"},
            {"word": "plante", "result": "rien"},
        ]})
        a.feedback_weights(state)
        expected = a.idf * [0.8 * 0.8 / 1.3, 0.8 * 0.5 / 1.3, 0, 1]
        np.testing.assert_allclose(a.build_query(), expected / np.linalg.norm(expected))
        a.new_game()
        self.assertFalse(a.query_weights)
        self.assertFalse(a.hint_history)

    def test_hidden_article_filtered_before_ranking(self):
        a = self.agent
        a.TOP_K = 1
        query = np.array([0, 1, 0, 0])
        # The hidden row is a perfect match. The best visible row must replace it.
        rows, _ = a.retrieve_articles(query)
        self.assertEqual([a.pageids[i] for i in rows], [90])
        a.base._set_hidden(90)
        a.new_game()
        rows, _ = a.retrieve_articles(query)
        self.assertEqual([a.pageids[i] for i in rows], [27])

    def test_posterior_consensus_and_length(self):
        a = self.agent
        a.query_weights = {"science": 1.0}
        rows, weights = a.retrieve_articles(a.build_query())
        # Equal lexical similarity, square-root posterior odds of two to one.
        self.assertEqual([a.pageids[i] for i in rows], [90, 10])
        np.testing.assert_allclose(weights, [2 / 3, 1 / 3])
        scores = a.exploitation_scores(np.full(4, 0.5), {"title": [{"length": 6}]})
        by_word = dict(zip(a.words, scores))
        self.assertAlmostEqual(by_word["radium"], (2 / 3) ** 1.5 * np.log(4))
        self.assertAlmostEqual(by_word["atome"], (1 / 3) ** 1.5 * np.log(4) * 0.25)
        self.assertLess(by_word["plante"], min(by_word["atome"], by_word["radium"]))

    def test_fallback_with_no_positive_visible_match(self):
        a = self.agent
        a.base._set_hidden(90)
        a.new_game()
        prob = np.array([0.6, 0.7, 0.4, 0.3])
        state = {"title": [{"length": 6}]}
        for weights in [{}, {"science": -1}, {"unknown": 1}, {"radium": 1}]:
            a.query_weights = weights
            np.testing.assert_allclose(a.exploitation_scores(prob, state),
                                       [0.075, 0.4, 0.6, 0.175])
