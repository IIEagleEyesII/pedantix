"""V4: exploit the vocabulary of articles retrieved from positive feedback.

Keep this file beside agent_lab.py. The V3.1 agent still handles feedback,
Bayesian updates, the round budget, duplicate suppression and MMR exploration.
"""

import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer, normalize

if __package__:
    from .agent_lab import Agent as V31Agent
else:  # evaluer.py imports the submission as a standalone module.
    from agent_lab import Agent as V31Agent


class Agent(V31Agent):
    TOP_K = 20
    POSTERIOR_POWER = 0.5
    CONSENSUS_POWER = 1.5

    def __init__(self, base):
        super().__init__(base)
        self.base = base
        self.build_retrieval_index()
        self.new_game()

    def build_retrieval_index(self):
        """One CSR row per introduction, in the same lemma order as cluster_df."""
        self.pageids = sorted(self.articles)
        self.row_clusters = np.array([self.clusters[p] for p in self.pageids])
        vocabulary = sorted(self.lemma_to_idx, key=self.lemma_to_idx.get)
        encoder = MultiLabelBinarizer(classes=vocabulary, sparse_output=True)
        self.presence = encoder.fit_transform(
            self.articles[p] for p in self.pageids
        ).astype(np.float64)
        self.presence.sort_indices()

        df = np.array([self.df[word] for word in vocabulary])
        self.idf = np.log(len(self.pageids) / df)
        weighted = self.presence.multiply(self.idf).tocsr()
        self.tfidf = normalize(weighted, norm="l2", copy=False)

    def new_game(self):
        super().new_game()
        self.query_weights = {}
        # The evaluator changes the hidden article just before each new game.
        self.visible = np.array([self.base.contains(p) for p in self.pageids])

    def feedback_weights(self, state):
        """Reuse the exact evidence used by update_beliefs, including shared hints."""
        self.query_weights = super().feedback_weights(state)
        return self.query_weights

    def build_query(self):
        """Misses inform the posterior but do not enter the lexical query."""
        query = np.zeros_like(self.idf)
        for word, weight in self.query_weights.items():
            i = self.lemma_to_idx.get(word)
            if i is not None and weight > 0:
                query[i] = weight * self.idf[i]
        norm = np.linalg.norm(query)
        return query / norm if norm > 0 else query

    def retrieve_articles(self, query):
        """Return the best visible row indices and their normalized relevance."""
        cosine = self.tfidf @ query
        relevance = cosine * self.posterior[self.row_clusters] ** self.POSTERIOR_POWER
        candidates = np.flatnonzero(self.visible & (relevance > 0))
        order = np.argsort(-relevance[candidates], kind="stable")
        rows = candidates[order[:self.TOP_K]]
        weights = relevance[rows]
        if rows.size:
            weights = weights / weights.sum()
        return rows, weights

    def exploitation_scores(self, prob, state, gamma=0.25):
        """Score local consensus, preserving V3.1's soft title-length preference."""
        fallback = super().exploitation_scores(prob, state, gamma)
        if not self.query_weights:
            return fallback

        rows, weights = self.retrieve_articles(self.build_query())
        if not rows.size:
            return fallback

        # Use binary presence here. Reusing the TF-IDF rows would count IDF twice.
        local_df = self.presence[rows].T @ weights
        scores = local_df ** self.CONSENSUS_POWER * self.idf
        # The parent method applies the length penalty and the MMR word ordering.
        local = super().exploitation_scores(scores, state, gamma)
        # Keep unsupported words behind every positive score. If all supported
        # words have been tried, fill remaining slots in V3.1 order.
        return np.where(local > 0, local, fallback - 1.0)
