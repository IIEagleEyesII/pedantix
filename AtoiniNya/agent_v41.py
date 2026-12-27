"""V4.1: retrieve passages across all sections, independently of V4.4.

Keep the V3.1 lemma vocabulary for Bayesian updates and exploration. Use
surface words for passage retrieval so rare names can be guessed directly.
"""

from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize as l2_normalize

from pedantix import STOP_WORDS, normalize, revealed_from_start

if __package__:
    from .agent_v4 import Agent as V4Agent, V31Agent
else:
    from agent_v4 import Agent as V4Agent, V31Agent


class Agent(V4Agent):
    def build_retrieval_index(self):
        """One binary TF-IDF row per passage. Keep the original passage IDs."""
        self.passage_ids = []
        clusters = []

        def texts():
            for i, passage in self.base:
                self.passage_ids.append(i)
                # A page without an introduction has no cluster assignment.
                clusters.append(self.clusters.get(passage["pageid"], -1))
                yield passage["text"]

        vectorizer = CountVectorizer(
            binary=True, dtype=np.float32, stop_words=sorted(STOP_WORDS),
            token_pattern=r"(?u)\b[^\W\d_]{2,}\b",
        )
        matrix = vectorizer.fit_transform(texts())
        self.row_clusters = np.asarray(clusters)
        self.term_index = vectorizer.vocabulary_
        self.terms = vectorizer.get_feature_names_out()
        self.idf = np.log(matrix.shape[0] / np.bincount(matrix.indices))
        # Keep a compact binary matrix for local DF and a transposed index
        # for reading only the postings of words in the current query.
        self.presence = matrix.astype(bool)
        matrix.data *= self.idf[matrix.indices]
        self.postings = l2_normalize(matrix, copy=False).T.tocsr()

    def new_game(self):
        V31Agent.new_game(self)
        self.query_weights = {}
        self.visible = np.fromiter(
            (self.base.visible(i) for i in self.passage_ids), dtype=bool
        )

    def build_query(self):
        """Sparse query represented by the indices and values of positive terms."""
        indices, values = [], []
        for word, weight in self.query_weights.items():
            i = self.term_index.get(word)
            if i is not None and weight > 0 and self.idf[i] > 0:
                indices.append(i)
                values.append(weight * self.idf[i])
        if values:
            values = np.asarray(values) / np.linalg.norm(values)
        return indices, values

    def retrieve_passages(self):
        indices, values = self.build_query()
        if not indices:
            return [], []
        cosine = self.postings[indices].T @ values
        candidates = np.flatnonzero(self.visible & (cosine > 0))
        if not candidates.size:
            return [], []
        # Assign an unclustered page the mean posterior probability.
        belief = np.append(self.posterior, self.posterior.mean())
        relevance = cosine[candidates] * belief[self.row_clusters[candidates]] ** self.POSTERIOR_POWER
        order = np.argsort(-relevance, kind="stable")[:self.TOP_K]
        order = order[relevance[order] > 0]
        if not order.size:
            return [], []
        weights = relevance[order]
        return candidates[order], weights / weights.sum()

    def rank_surface_words(self, state, gamma=0.25):
        """Restrict scoring to the words of the retrieved passages."""
        rows, weights = self.retrieve_passages()
        if not len(rows):
            return []
        lengths = {t["length"] for t in state["title"] if "length" in t}
        local_df = Counter()
        for row, weight in zip(rows, weights):
            start, end = self.presence.indptr[row:row + 2]
            for i in self.presence.indices[start:end]:
                local_df[i] += weight
        scores = {}
        for i, df in local_df.items():
            word = self.terms[i]
            if self.idf[i] > 0 and not revealed_from_start(word):
                penalty = 1.0 if len(word) in lengths else gamma
                scores[word] = df ** self.CONSENSUS_POWER * self.idf[i] * penalty
        return sorted(scores, key=lambda w: (-scores[w], w))

    def exploitation_scores(self, prob, state, gamma=0.25):
        # The inherited selection loop is used only as a cluster-only fallback.
        return V31Agent.exploitation_scores(self, prob, state, gamma)

    def select_guesses(self, gain, prob, state, k, lambda_=0.5):
        if not 0 <= lambda_ <= 1:
            raise ValueError("lambda_ must be between 0 and 1")
        _, budget = self.allocate_guesses(k)
        ranked = self.rank_surface_words(state) if budget else []
        if not ranked:
            return super().select_guesses(gain, prob, state, k, lambda_)

        used = {normalize(a["word"]) for turn in state["history"] for a in turn["answers"]}
        available = np.ones(len(self.words), dtype=bool)
        for key in used:
            available[self.variants.get(key, [])] = False
        gain = gain[self.order]
        best = gain[available].max(initial=0)
        if best > 0:
            gain /= best
        guesses = []
        redundancy = np.zeros(len(self.words))

        def take(word):
            key = normalize(word)
            used.add(key)
            guesses.append(word)
            variants = self.variants.get(key, [])
            available[variants] = False
            # New surface words have no introduction-based cluster profile.
            if variants:
                i = next((j for j in variants if self.words[j] == word), variants[0])
                np.maximum(redundancy, self.profiles @ self.profiles[i], out=redundancy)

        for word in ranked:
            if len(guesses) == budget:
                break
            if normalize(word) not in used:
                take(word)

        fallback = self.exploitation_scores(prob, state)
        while len(guesses) < k and available.any():
            if len(guesses) < budget:
                scores = fallback
            else:
                scores = lambda_ * gain - (1 - lambda_) * redundancy
            take(self.words[np.argmax(np.where(available, scores, -np.inf))])
        return guesses
