"""V2.1: rank guesses by information gain and diversity across article clusters."""

from pedantix import normalize, revealed_from_start
import re
from collections import defaultdict, Counter
import spacy
import numpy as np
from sklearn.cluster import KMeans
from scipy.special import softmax
from scipy.special import entr

# Mots d'au moins 2 lettres (ceux d'une lettre sont révélés d'office), sans chiffres
WORD_RE = re.compile(r"[^\W\d_]{2,}")

class Agent:

    def __init__(self, base):
        #Preprocessing
        self.nlp = spacy.load("fr_core_news_md", disable=["parser", "ner"]) # Lemmatization & POS
        self.df, self.articles = self.count_words(base) #Df , lemma sets per article
        #Article clustering
        pageids, X = self.compute_article_embeddings(base) #Uses E5 (intro) passage embeddings to compute article embeddings
        self.clusters = self.cluster_articles(pageids, X) #K-means to cluster embedded articles
        self.cluster_sizes = Counter(self.clusters.values())
        #Initial entropy
        self.initial_entropy = self.compute_entropy( list(self.cluster_sizes.values()))
        #Document frequency per cluster
        self.cluster_df, self.lemma_to_idx = self.compute_cluster_df() #lemmas.clusters, M_i,j=count(w_j for articles in cluster) || correspondance lema->idx
        #Information gain
        self.ig = self.compute_information_gain() #information gain of each lemma
        self.prepare_mmr()
        self.LEVELS = {"froid": 0.1, "tiède": 0.3, "chaud": 0.5, "brûlant": 0.8}
        self.BETA = 0.25
        self.prior = np.array([
            self.cluster_sizes[k] / len(self.clusters)
            for k in range(len(self.cluster_sizes))
        ])
        self.likelihood = self.initialize_likelihood()
        self.word_entropy = self.binary_entropy(self.likelihood)

    def exploitation_scores(self, prob, state, gamma=0.25):
        # Lengths of remaining hidden title words
        lengths = [
            t["length"] for t in state["title"]
            if "length" in t
        ]

        # Boolean vector indicating matching lengths
        match = np.isin(self.lengths, lengths)

        # Apply soft length penalty
        return prob[self.order] * np.where(match, 1.0, gamma)

    def allocate_guesses(self, k):
        entropy = self.compute_entropy(self.posterior)

        ratio = entropy / self.initial_entropy if self.initial_entropy > 0 else 0
        ratio = np.clip(ratio, 0, 1)

        n_explore = max(min(2, k), round(k * ratio))
        n_exploit = k - n_explore

        return n_explore, n_exploit

    def dynamic_information_gain(self):
        # Marginal probability of each lemma
        prob = self.likelihood @ self.posterior

        # Marginal entropy
        H_marginal = self.binary_entropy(prob)

        # Conditional entropy
        H_conditional = self.word_entropy @ self.posterior

        # Information gain
        gain = H_marginal - H_conditional

        return np.maximum(gain, 0), prob

    def binary_entropy(self, p):
        return (entr(p) + entr(1 - p)) / np.log(2)

    def update_beliefs(self, state):
        log_p = np.log(self.prior)
        weights = self.feedback_weights(state)

        for word, weight in weights.items():
            i = self.lemma_to_idx.get(word)

            if i is None:
                continue

            p = self.likelihood[i]

            if weight == -1:
                log_p += np.log1p(-p)

            elif weight > 0:
                log_p += weight * np.log(p)

        self.posterior = softmax(log_p)

        return self.posterior

    def initialize_likelihood(self):
        eps = 0.5

        sizes = np.array([
            self.cluster_sizes[k]
            for k in range(len(self.cluster_sizes))
        ])

        return (self.cluster_df + eps) / (sizes + 2 * eps)

    def feedback_weights(self, state):
        contributions = self.shared_contributions(state)
        weights = {}

        for turn in state["history"]:
            for answer in turn["answers"]:
                word = answer["word"]
                result = answer["result"]

                if result in ("exact", "même lemme"):
                    weights[word] = 1.0

                elif result == "rien":
                    weights[word] = -1.0

                elif result == "proche" and word in contributions:
                    weights[word] = self.proximity_score(
                        contributions[word]
                    )

        return weights

    def shared_contributions(self, state):
        contributions = defaultdict(list)

        for i, token in enumerate(state["tokens"]):
            near = token.get("near")

            if not near:
                continue

            word = near["word"]
            level = near["level"]

            # Memorize the hint associated with this token
            self.hint_history[i][word] = self.LEVELS[level]

            # Distribute the evidence proportionally
            hints = self.hint_history[i]
            M = max(hints.values())
            total = sum(hints.values())

            for guess, weight in hints.items():
                contributions[guess].append(M * weight / total)

        return contributions

    def proximity_score(self, contributions):
        if not contributions:
            return 0.0

        M = max(contributions)
        R = sum(contributions) - M

        return M * (1 + self.BETA * R / (1 + R))

    def count_active_hints(self, state):
        active = defaultdict(Counter)
        for token in state["tokens"]:
            near = token.get("near")
            if near:
                active[near["word"]][near["level"]] += 1
        return active

    def prepare_mmr(self):
        # Deterministic alphabetical ordering
        self.words = sorted(self.lemma_to_idx)
        self.lengths = np.array([len(w) for w in self.words])
        self.order = [self.lemma_to_idx[w] for w in self.words]

        # L2-normalized cluster frequency profiles
        M = self.cluster_df[self.order].astype(float)
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        self.profiles = M / np.maximum(norms, 1)

        # Group equivalent spelling variants
        self.variants = defaultdict(list)

        for i, word in enumerate(self.words):
            self.variants[normalize(word)].append(i)

    def select_guesses(self, gain, prob, state, k, lambda_=0.5):
        if not 0 <= lambda_ <= 1:
            raise ValueError("lambda_ must be between 0 and 1")

        gain = gain[self.order]
        available = np.ones(len(gain), dtype=bool)

        # Exclude previously proposed words
        for turn in state["history"]:
            for answer in turn["answers"]:
                key = normalize(answer["word"])
                available[self.variants.get(key, [])] = False

        if not available.any():
            return []

        # Normalize information gain
        best = gain[available].max()

        if best > 0:
            gain /= best

        # Allocate exploration and exploitation slots
        _, n_exploit = self.allocate_guesses(k)

        # Compute exploitation scores
        target = self.exploitation_scores(prob, state)

        guesses = []
        redundancy = np.zeros(len(gain))

        for j in range(k):
            if not available.any():
                break

            if j < n_exploit:
                # Exploitation
                scores = target

            elif not guesses:
                # First exploratory guess
                scores = gain

            else:
                # Exploration through MMR
                scores = lambda_ * gain - (1 - lambda_) * redundancy

            # Select the best available candidate
            i = np.argmax(np.where(available, scores, -np.inf))

            word = self.words[i]
            guesses.append(word)

            # Exclude equivalent variants
            available[self.variants[normalize(word)]] = False

            # Update redundancy
            similarities = self.profiles @ self.profiles[i]
            redundancy = np.maximum(redundancy, similarities)

        return guesses

    def display_clusters(self, cluster_id=None, limit=None):
        """Show the highest global IG among the lemmas of each article and cluster."""
        if cluster_id is not None and cluster_id not in self.cluster_sizes:
            raise ValueError(f"Unknown cluster {cluster_id}")
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")

        def best_lemma(lemmas):
            # Break ties alphabetically, even when iterating over a set.
            return min(lemmas, key=lambda w: (-self.ig[w], w), default=None)

        def score_text(word):
            return "—" if word is None else f"{word} ({self.ig[word]:.6f} bits)"

        groups = defaultdict(list)
        for pageid, cluster in self.clusters.items():
            if cluster_id is None or cluster == cluster_id:
                word = best_lemma(self.articles.get(pageid, ()))
                groups[cluster].append((self.titles[pageid], word))

        for cluster, rows in sorted(groups.items()):
            # The maximum over all lemmas is also the maximum over article winners.
            winner = best_lemma(word for _, word in rows if word is not None)
            print(f"\nCluster {cluster} | {len(rows)} articles | Best global IG: {score_text(winner)}")
            rows.sort(key=lambda row: row[0].casefold())
            for title, word in rows[:limit]:
                print(f"  {title} | {score_text(word)}")

    def display_lemma_by_IG(self):
        ranking = sorted(
            self.ig.items(),
            key=lambda item: (-item[1], item[0])
        )

        print(f"{'Lemma':<20} {'IG':<12} {'DF':<10}")

        for lemma, ig in ranking[:50]:
            print(f"{lemma:<20} {ig:<12.6f} {self.df[lemma]:<10}")


    def compute_information_gain(self):
        information_gain = {}
        # Cluster sizes ordered by cluster ID
        sizes = np.array([
            self.cluster_sizes[k]
            for k in range(len(self.cluster_sizes))])
        N = np.sum(sizes)
        for lemma, i in self.lemma_to_idx.items():
            # Distribution of articles containing the lemma
            presence = self.cluster_df[i]
            # Distribution of articles not containing the lemma
            absence = sizes - presence
            # Conditional entropies
            H_presence = self.compute_entropy(presence)
            H_absence = self.compute_entropy(absence)
            # Probability of encountering the lemma
            p = self.df[lemma] / N
            # Information gain
            information_gain[lemma] = self.initial_entropy - (
                    p * H_presence + (1 - p) * H_absence
            )
        return information_gain

    def compute_cluster_df(self):
        lemma_to_idx = {
            lemma: i for i, lemma in enumerate(self.df)
        }

        M = np.zeros(
            (len(self.df), len(self.cluster_sizes)),
            dtype=np.int32
        )

        for pageid, vocabulary in self.articles.items():
            cluster = self.clusters[pageid]

            for lemma in vocabulary:
                M[lemma_to_idx[lemma], cluster] += 1

        return M, lemma_to_idx

    def compute_entropy(self, counts):
        """
        H(C) = -sum(i=1,K){P(C_i)*log_2(P(C_i))}
        """
        counts = np.asarray(counts, dtype=float)
        counts = counts[counts > 0]

        if counts.size == 0:
            return 0.0

        probabilities = counts / np.sum(counts)
        return -np.sum(probabilities * np.log2(probabilities))

    def count_words(self,base):
        #group words by article
        articles = defaultdict(set)
        self.titles = {}
        for _, passage in base:
            if passage["section"] is None:
                pageid = passage["pageid"]
                self.titles[pageid] = passage["title"]
                doc = self.nlp(passage["text"])

                for token in doc:
                    if token.pos_ not in {"NOUN", "PROPN", "ADJ"}: #Filter grammatical categories
                        continue

                    word = token.text
                    lemma = token.lemma_.lower() #use canonical form (grande -> grand)

                    if not WORD_RE.fullmatch(lemma):
                        continue

                    if not revealed_from_start(word) and not revealed_from_start(lemma):
                        articles[pageid].add(lemma)

        df = Counter()
        for vocabulary in articles.values():
            df.update(vocabulary)
        return df, articles

    def compute_article_embeddings(self, base):
        """
        Average introduction passage vectors and normalize each article.
        Return pageids and X, where row i represents pageids[i].
        """
        embeddings = defaultdict(list)
        tmp = {}

        for i, passage in base:
            if passage["section"] is None:
                pageid = passage["pageid"]
                embeddings[pageid].append(base.embeddings[i])

        for pageid, vectors in embeddings.items():
            tmp[pageid] = np.mean(vectors, axis=0)
            tmp[pageid] /= np.linalg.norm(tmp[pageid])

        return list(tmp.keys()), np.stack(list(tmp.values()))

    def cluster_articles(self, pageids, X, k=50):
        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = kmeans.fit_predict(X)

        return dict(zip(pageids, labels))

    def new_game(self):
        self.hint_history = defaultdict(dict)
        self.posterior = self.prior.copy()

    def next_guesses(self, state, k):
        if k <= 0 or state.get("over"):
            return []

        # Bayesian update
        self.update_beliefs(state)

        # Dynamic information gain and marginal probabilities
        gain, prob = self.dynamic_information_gain()

        # Adaptive exploration and exploitation
        return self.select_guesses(gain, prob, state, k)
