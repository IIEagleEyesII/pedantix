"""V3: update beliefs from feedback and choose a new batch every round.

Run with evaluer.py from the project root. Requires the local V2.1 Agent.
Set V3_TRACE=1 to print the predicted clusters and the two guess lists.
Set V3_POLICY=soft for the variant with a soft length preference and
two reserved exploration slots.
"""
import os
from collections import Counter, defaultdict

import numpy as np
from scipy.special import entr, softmax

from AtoiniNya.agent import Agent as V2Agent
from pedantix import normalize


class Agent(V2Agent):
    LEVELS = {"froid": 0.1, "tiède": 0.3, "chaud": 0.5, "brûlant": 0.8}
    BETA = 0.25
    EPSILON = 0.5
    MMR_LAMBDA = 0.5

    def __init__(self, base):
        super().__init__(base)
        self.prepare_feedback_model()

    def prepare_feedback_model(self):
        # Keep cluster IDs in numerical order and break word ties alphabetically.
        sizes = np.array([self.cluster_sizes[j] for j in range(len(self.cluster_sizes))])
        self.policy = os.getenv("V3_POLICY", "strict")
        if self.policy not in {"strict", "soft"}:
            raise ValueError("V3_POLICY must be strict or soft")
        self.prior = sizes / sizes.sum()
        self.words_v3 = sorted(self.ig)
        self.index = {w: i for i, w in enumerate(self.words_v3)}
        self.variants = defaultdict(list)
        for word, i in self.index.items():
            self.variants[normalize(word)].append(i)
        self.lengths = np.array([len(w) for w in self.words_v3])

        counts = self.cluster_df[[self.lemma_to_idx[w] for w in self.words_v3]]
        # Smoothed P(word present | cluster) for finite log likelihoods.
        self.likelihood = (counts + self.EPSILON) / (sizes + 2 * self.EPSILON)
        # Empirical rates reproduce the original IG calculation at the prior.
        self.rates = counts / sizes
        self.word_entropy = self.binary_entropy(self.rates)
        self.profiles = counts / np.maximum(np.linalg.norm(counts, axis=1, keepdims=True), 1)
        self.new_game()

    def new_game(self):
        self.posterior = self.prior.copy()
        self.entropy = self.compute_entropy(self.prior)

    @staticmethod
    def binary_entropy(p):
        p = np.clip(p, 0, 1)
        return (entr(p) + entr(1 - p)) / np.log(2)

    def feedback_weights(self, state):
        """One weight per guess. A negative value denotes an observed miss."""
        active = defaultdict(Counter)
        for token in state["tokens"]:
            near = token.get("near")
            if near and near["level"] in self.LEVELS:
                active[near["word"]][near["level"]] += 1

        weights = {}
        for turn in state["history"]:
            for answer in turn["answers"]:
                word, result = answer["word"], answer["result"]
                if result in ("exact", "même lemme"):
                    weights[word] = 1.0
                elif result == "rien":
                    weights[word] = -1.0
                elif result == "proche" and word in active:
                    # Only count hints still displayed. A displaced hint is not a miss.
                    counts = active[word]
                    strongest = max(self.LEVELS[level] for level in counts)
                    rest = sum(self.LEVELS[level] * n for level, n in counts.items()) - strongest
                    weights[word] = strongest * (1 + self.BETA * rest / (1 + rest))
        return weights

    def update_beliefs(self, state):
        # Rebuild from the prior so replaying a state never counts evidence twice.
        log_p = np.log(self.prior)
        for word, weight in self.feedback_weights(state).items():
            if word not in self.index:
                continue
            p = self.likelihood[self.index[word]]
            if weight < 0:
                log_p += np.log1p(-p)
            else:
                log_p += weight * np.log(p)
        self.posterior = softmax(log_p)
        self.entropy = self.compute_entropy(self.posterior)
        return self.posterior

    def next_guesses(self, state, k):
        if k <= 0 or state.get("over"):
            return []
        belief = self.update_beliefs(state)
        available = np.ones(len(self.words_v3), dtype=bool)
        for turn in state["history"]:
            for answer in turn["answers"]:
                available[self.variants.get(normalize(answer["word"]), [])] = False

        def take(i):
            word = self.words_v3[i]
            available[self.variants[normalize(word)]] = False
            return word

        # Information gain using I(C;W) = H(W) - E_C[H(W | C)].
        # Estimate each word's probability with the current cluster beliefs.
        prob = self.rates @ belief
        gain = np.maximum(0, self.binary_entropy(prob) - self.word_entropy @ belief)
        if gain.max() > 0:
            gain /= gain.max()

        # Reserve more targeted guesses as uncertainty falls.
        ratio = self.entropy / self.initial_entropy if self.initial_entropy > 0 else 0
        n_explore = k if not state["history"] else round(k * float(np.clip(ratio, 0, 1)))
        if self.policy == "soft":
            n_explore = max(n_explore, min(2, k))
        lengths = [t["length"] for t in state["title"] if "length" in t]
        targeted = []
        if n_explore < k and lengths:
            same_length = np.isin(self.lengths, lengths)
            # Inflected forms may have a different length from their lemma.
            penalty = 0.25 if self.policy == "soft" else 0.0
            target_score = prob * np.where(same_length, 1.0, penalty)
            for _ in range(k - n_explore):
                mask = available & (target_score > 0)
                if not mask.any():
                    break
                targeted.append(take(int(np.argmax(np.where(mask, target_score, -np.inf)))))

        # Apply MMR within this batch. The history already shapes the posterior.
        redundancy = np.zeros(len(available))
        for word in targeted:
            np.maximum(redundancy, self.profiles @ self.profiles[self.index[word]], out=redundancy)
        explore = []
        for _ in range(k - len(targeted)):
            if not available.any():
                break
            scores = self.MMR_LAMBDA * gain - (1 - self.MMR_LAMBDA) * redundancy
            scores[~available] = -np.inf
            i = int(np.argmax(scores))
            explore.append(take(i))
            np.maximum(redundancy, self.profiles @ self.profiles[i], out=redundancy)

        if os.getenv("V3_TRACE") == "1":
            top = ", ".join(f"{i}={belief[i]:.1%}" for i in np.argsort(-belief)[:3])
            print(f"Round {len(state['history']) + 1} | H={self.entropy:.3f} bits | {top}"
                  f" | explore={explore} | target={targeted}", flush=True)
        return targeted + explore
