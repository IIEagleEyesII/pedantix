"""V4.4 experiment: split exploitation between V4 and V3.1, keeping V4 intact."""

import numpy as np
from pedantix import normalize

if __package__:
    from .agent_v4 import Agent as V4Agent, V31Agent
else:
    from agent_v4 import Agent as V4Agent, V31Agent


class Agent(V4Agent):
    @staticmethod
    def split_exploitation(slots):
        """Reserve a quarter for cluster guesses, rounding halves up."""
        cluster = (slots + 2) // 4
        return slots - cluster, cluster

    def select_guesses(self, gain, prob, state, k, lambda_=0.5):
        if not 0 <= lambda_ <= 1:
            raise ValueError("lambda_ must be between 0 and 1")

        n_explore, n_exploit = self.allocate_guesses(k)
        n_local, n_cluster = self.split_exploitation(n_exploit)
        if not n_cluster:
            return super().select_guesses(gain, prob, state, k, lambda_)

        available = np.ones(len(self.words), dtype=bool)
        for turn in state["history"]:
            for answer in turn["answers"]:
                available[self.variants.get(normalize(answer["word"]), [])] = False
        if not available.any():
            return []

        gain = gain[self.order]
        best = gain[available].max()
        if best > 0:
            gain /= best

        # Use independent rankings so the scales never have to be calibrated.
        local = super().exploitation_scores(prob, state)
        cluster = V31Agent.exploitation_scores(self, prob, state)
        redundancy = np.zeros(len(self.words))
        guesses = []

        def take(scores):
            i = np.argmax(np.where(available, scores, -np.inf))
            word = self.words[i]
            guesses.append(word)
            available[self.variants[normalize(word)]] = False
            np.maximum(redundancy, self.profiles @ self.profiles[i], out=redundancy)

        for scores, count in ((local, n_local), (cluster, n_cluster)):
            for _ in range(count):
                if not available.any():
                    return guesses
                take(scores)

        # Both sets of targeted guesses participate in the usual MMR penalty.
        for _ in range(n_explore):
            if not available.any():
                break
            take(lambda_ * gain - (1 - lambda_) * redundancy)
        return guesses
