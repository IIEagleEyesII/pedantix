"""Pédantix • Achraf Atoini and Kevin Nya • UMONS, Défi 3.

Offline Agent for the course evaluator (Python 3.12/3.13).
All indexes are built in memory. No validation text, external model or file is
needed at runtime. See the accompanying report for experiments and AI use.

Sources used in this implementation:
  [1] Dupont & Vandenhove, UMONS Défi 3, 2026–27: specification, base.py,
      pedantix.py, evaluer.py and agent_exemple.py (interface and filters).
  [2] UMONS NLP lectures and TP1: TF-IDF, cosine similarity, spaCy.
      The multilingual-e5-small vectors are supplied with the course corpus.
  [3] Carbonell & Goldstein (SIGIR 1998), The Use of MMR, Diversity-Based
      Reranking for Reordering Documents and Producing Summaries.
  [4] Cormack, Clarke & Büttcher (SIGIR 2009), Reciprocal Rank Fusion
      Outperforms Condorcet and Individual Rank Learning Methods.
  [5] Our development code: https://github.com/IIEagleEyesII/pedantix.git
      ChatGPT/Codex assisted with design, code, testing and consolidation.
"""

import re
from collections import Counter, defaultdict

import numpy as np
import spacy
from scipy.special import entr, softmax
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize as l2_normalize

from pedantix import STOP_WORDS, WORD_RE, normalize, revealed_from_start


LEMMA = re.compile(r"[^\W\d_]{2,}")
HINTS = {"froid": 0.1, "tiède": 0.3, "chaud": 0.5, "brûlant": 0.8}
LENGTH_PENALTY = 0.25


def binary_entropy(p):
    """Entropy of a binary occurrence indicator, in bits."""
    return (entr(p) + entr(1 - p)) / np.log(2)


def entropy(q):
    return float(entr(q / q.sum()).sum() / np.log(2))


def feedback_weights(state, hints):
    """Split each still-visible token's evidence across its successive hints."""
    shares = defaultdict(list)
    for position, token in enumerate(state["tokens"]):
        near = token.get("near")
        if near is None:
            continue
        observed = hints[position]
        observed[near["word"]] = HINTS[near["level"]]
        maximum = max(observed.values())
        total = sum(observed.values())
        for word, value in observed.items():
            shares[word].append(maximum * value / total)

    weights = {}
    for turn in state["history"]:
        for answer in turn["answers"]:
            word, result = answer["word"], answer["result"]
            if result in ("exact", "même lemme"):
                weights[word] = 1.0
            elif result == "rien":
                weights[word] = -1.0
            elif result == "proche" and word in shares:
                strongest = max(shares[word])
                rest = sum(shares[word]) - strongest
                weights[word] = strongest * (1 + 0.25 * rest / (1 + rest))
    return weights


def fuse_rankings(rankings, limit=20, c=60):
    """RRF [4]. Each page contributes at most once per source. Ranks start at 1."""
    scores = Counter()
    for ranking in rankings:
        for rank, page in enumerate(dict.fromkeys(ranking), 1):
            scores[page] += 1.0 / (c + rank)
    pages = sorted(scores, key=lambda p: (-scores[p], p))[:limit]
    total = sum(scores[p] for p in pages)
    return [(page, scores[page] / total) for page in pages]


def pool_passages(pageids, scores, top_n=3):
    """Mean of the best positive hits per page, plus their source row IDs."""
    rows = np.flatnonzero(scores > 0)
    if not rows.size:
        return np.empty(0, int), np.empty(0), np.empty((0, top_n), int)
    rows = rows[np.lexsort((-scores[rows], pageids[rows]))]
    pages = pageids[rows]
    starts = np.r_[0, np.flatnonzero(np.diff(pages)) + 1]
    counts = np.minimum(np.diff(np.r_[starts, len(rows)]), top_n)
    best = np.full((len(starts), top_n), -1, dtype=int)
    totals = np.zeros(len(starts))
    for j in range(top_n):
        valid = counts > j
        selected = rows[starts[valid] + j]
        best[valid, j] = selected
        totals[valid] += scores[selected]
    return pages[starts], totals / counts, best


class TopicModel:
    """Immutable article features, word likelihoods and exploration profiles."""

    def __init__(self, base):
        # [1, 2] Keep passage order for reproducible K-means initialization.
        nlp = spacy.load("fr_core_news_md", disable=["parser", "ner"])
        vectors = defaultdict(list)
        self.articles = defaultdict(set)
        for i, passage in base:
            if passage["section"] is not None:
                continue
            page = passage["pageid"]
            vectors[page].append(base.embeddings[i])
            words = self.articles[page]
            for token in nlp(passage["text"]):
                if token.pos_ not in {"NOUN", "PROPN", "ADJ"}:
                    continue
                lemma = token.lemma_.lower()
                if (LEMMA.fullmatch(lemma) and not revealed_from_start(token.text)
                        and not revealed_from_start(lemma)):
                    words.add(lemma)

        means = []
        for parts in vectors.values():
            v = np.mean(parts, axis=0)
            v /= np.linalg.norm(v) or 1.0
            means.append(v)
        kmeans = KMeans(n_clusters=min(50, len(means)), random_state=42, n_init=10)
        labels = kmeans.fit_predict(np.stack(means))
        self.clusters = dict(zip(vectors, labels))
        sizes = np.bincount(labels)
        self.prior = sizes / sizes.sum()
        self.initial_entropy = entropy(self.prior)

        # Matrix columns are in the same alphabetical order as the guess list.
        self.pages = np.array(sorted(self.articles))
        self.page_topics = np.array([self.clusters[p] for p in self.pages])
        encoder = MultiLabelBinarizer(sparse_output=True)
        presence = encoder.fit_transform(self.articles[p] for p in self.pages)
        self.words = encoder.classes_.tolist()
        self.index = {w: i for i, w in enumerate(self.words)}
        self.lengths = np.array([len(w) for w in self.words])
        self.variants = defaultdict(list)
        for i, word in enumerate(self.words):
            self.variants[normalize(word)].append(i)

        counts = np.zeros((len(self.words), len(sizes)), dtype=np.int32)
        row, col = presence.nonzero()
        np.add.at(counts, (col, self.page_topics[row]), 1)
        self.profiles = l2_normalize(counts.astype(float))
        self.likelihood = (counts + 0.5) / (sizes + 1.0)
        self.word_entropy = binary_entropy(self.likelihood)
        self.idf = np.log(len(self.pages) / counts.sum(axis=1))
        self.tfidf = l2_normalize(presence.multiply(self.idf).tocsr(), copy=False)

    def update(self, weights):
        # Historical shares change, so replay once from the original prior.
        log_mass = np.log(self.prior)
        for word, weight in weights.items():
            i = self.index.get(word)
            if i is None:
                continue
            p = self.likelihood[i]
            if weight == -1:
                log_mass += np.log1p(-p)
            elif weight > 0:
                log_mass += weight * np.log(p)
        posterior = softmax(log_mass)
        marginal = self.likelihood @ posterior
        gain = binary_entropy(marginal) - self.word_entropy @ posterior
        return posterior, marginal, np.maximum(gain, 0)

    def rank_pages(self, weights, posterior, visible, depth):
        query = np.zeros_like(self.idf)
        for word, weight in weights.items():
            i = self.index.get(word)
            if i is not None and weight > 0:
                query[i] = weight * self.idf[i]
        norm = np.linalg.norm(query)
        if not norm:
            return []
        score = self.tfidf @ (query / norm)
        score *= np.sqrt(posterior[self.page_topics])
        valid = np.flatnonzero(visible & (score > 0))
        order = np.argsort(-score[valid], kind="stable")[:depth]
        return self.pages[valid[order]]


class PassageIndex:
    """Full-text retrieval using original word forms, including rare names."""

    def __init__(self, base, clusters):
        self.ids = []
        self.pages = []
        self.years = defaultdict(list)

        def texts():
            for i, passage in base:
                # The evaluator's passage ID need not equal our matrix row.
                row = len(self.ids)
                self.ids.append(i)
                self.pages.append(passage["pageid"])
                text = passage["text"]
                for year in set(re.findall(r"\b[12][0-9]{3}\b", text)):
                    self.years[year].append(row)
                yield text

        vectorizer = CountVectorizer(
            binary=True, dtype=np.float32, stop_words=sorted(STOP_WORDS),
            token_pattern=r"(?u)\b[^\W\d_]{2,}\b",
        )
        matrix = vectorizer.fit_transform(texts())
        self.pages = np.asarray(self.pages)
        self.topics = np.array([clusters.get(p, -1) for p in self.pages])
        self.index = vectorizer.vocabulary_
        self.terms = vectorizer.get_feature_names_out()
        self.idf = np.log(matrix.shape[0] / np.bincount(matrix.indices))
        self.presence = matrix.astype(bool)
        matrix.data *= self.idf[matrix.indices]
        # Transpose so that each query reads only the relevant postings.
        self.postings = l2_normalize(matrix, copy=False).T.tocsr()

    def cosine(self, weights, visible):
        terms, values = [], []
        for word, weight in weights.items():
            i = self.index.get(word)
            if i is not None and weight > 0 and self.idf[i] > 0:
                terms.append(i)
                values.append(weight * self.idf[i])
        if not values:
            return np.zeros(len(visible))
        query = np.asarray(values) / np.linalg.norm(values)
        scores = self.postings[terms].T @ query
        scores[~visible] = 0
        return scores

    def rank_pages(self, cosine, posterior, depth):
        # A page without an introduction has topic -1 and receives mean mass.
        belief = np.append(posterior, posterior.mean())
        score = cosine * np.sqrt(belief[self.topics])
        pages, means, rows = pool_passages(self.pages, score)
        order = np.argsort(-means, kind="stable")[:depth]
        evidence = {pages[i]: rows[i][rows[i] >= 0] for i in order}
        return pages[order], evidence

    def words(self, row):
        start, end = self.presence.indptr[row:row + 2]
        return self.terms[self.presence.indices[start:end]]


def title_windows(text, pattern):
    """Keep ordered content words that fit each visible title slot [1]."""
    words = [w for w in WORD_RE.findall(text) if w.lower() not in STOP_WORDS]
    width = len(pattern)
    for start in range(len(words) - width + 1):
        for j, slot in enumerate(pattern):
            word = words[start + j]
            if isinstance(slot, int):
                if len(word) != slot or revealed_from_start(word):
                    break
            elif normalize(word) != slot:
                break
        else:
            yield tuple(words[start:start + width])


class Agent:
    """Course interface [1]. One instance is reused across games."""

    DEPTH = 100
    TITLE_PASSAGES = 180
    USE_TITLE_WINDOWS = True

    def __init__(self, base):
        self.base = base
        self.topics = TopicModel(base)
        self.passages = PassageIndex(base, self.topics.clusters)
        self.new_game()

    def new_game(self):
        self.hints = defaultdict(dict)
        self.window_cache = {}
        self.pattern = None
        self.visible = np.fromiter(
            (self.base.visible(i) for i in self.passages.ids), dtype=bool
        )
        self.page_visible = np.array([self.base.contains(p) for p in self.topics.pages])

    def global_idf(self, word):
        i = self.passages.index.get(word)
        if i is not None:
            return self.passages.idf[i]
        j = self.topics.index.get(word)
        return self.topics.idf[j] if j is not None else 0.0

    def retrieval_ranking(self, weights, posterior, cosine, lengths):
        intro = self.topics.rank_pages(weights, posterior, self.page_visible, self.DEPTH)
        passage, evidence = self.passages.rank_pages(cosine, posterior, self.DEPTH)
        local = Counter()
        for page, weight in fuse_rankings((intro, passage)):
            # One vote per article per word, including its best full-text hits.
            words = set(self.topics.articles.get(page, ()))
            for row in evidence.get(page, ()):
                words.update(self.passages.words(row))
            for word in words:
                local[word] += weight
        scores = {}
        for word, df in local.items():
            if not revealed_from_start(word):
                penalty = 1.0 if len(word) in lengths else LENGTH_PENALTY
                scores[word] = df ** 1.5 * self.global_idf(word) * penalty
        return sorted(scores, key=lambda w: (-scores[w], w))

    def title_ranking(self, state, cosine, used):
        """Search visible passages for complete title patterns, not just tokens."""
        pattern = tuple(slot["length"] if "length" in slot else normalize(slot["text"])
                        for slot in state["title"])
        if not pattern:
            return []
        if pattern != self.pattern:
            self.window_cache.clear()
            self.pattern = pattern

        # A date or a revealed part of the title can locate relevant mentions
        # even when the parent article was assigned an unrelated topic.
        relevance = cosine.copy()
        dates = {t["text"] for t in state["tokens"] if t.get("text") in self.passages.years}
        for year in sorted(dates):
            relevance[self.passages.years[year]] += 0.10
        for slot in state["title"]:
            if "text" in slot:
                i = self.passages.index.get(slot["text"].lower())
                if i is not None:
                    relevance[self.passages.postings.getrow(i).indices] += 0.35
        relevance[~self.visible] = 0
        rows = np.flatnonzero(relevance > 0)
        best = rows[np.argsort(-relevance[rows], kind="stable")[:self.TITLE_PASSAGES]]
        scores = Counter()
        for row in best:
            if row not in self.window_cache:
                text = self.base.passages[self.passages.ids[row]]["text"]
                self.window_cache[row] = list(title_windows(text, pattern))
            candidates = {}
            for window in self.window_cache[row]:
                missing = [w for w, slot in zip(window, pattern) if isinstance(slot, int)]
                if any(normalize(w) in used for w in missing):
                    continue
                for word in missing:
                    # Capitalization is a soft clue, not a requirement.
                    w = word.lower()
                    bonus = 1.5 if word[0].isupper() else 1.0
                    candidates[w] = max(candidates.get(w, 0), bonus)
            for word, bonus in candidates.items():
                scores[word] += bonus * relevance[row] ** 2
        return sorted(scores, key=lambda w: (-scores[w] * self.global_idf(w), w))

    def next_guesses(self, state, k):
        if k <= 0 or state.get("over"):
            return []
        model = self.topics
        weights = feedback_weights(state, self.hints)
        posterior, prob, gain = model.update(weights)
        ratio = entropy(posterior) / model.initial_entropy if model.initial_entropy else 0
        explore = max(min(2, k), round(k * float(np.clip(ratio, 0, 1))))
        targeted = k - explore
        # Reserve one quarter of targeted guesses for cluster probabilities.
        retrieval = targeted - (targeted + 2) // 4
        used = {normalize(a["word"]) for t in state["history"] for a in t["answers"]}
        available = np.ones(len(model.words), dtype=bool)
        for key in used:
            available[model.variants.get(key, [])] = False
        best = gain[available].max(initial=0)
        if best > 0:
            gain /= best
        lengths = {t["length"] for t in state["title"] if "length" in t}
        cluster = prob * np.where(np.isin(model.lengths, list(lengths)), 1.0, LENGTH_PENALTY)
        picks = []
        redundancy = np.zeros(len(model.words))

        def take(word):
            key = normalize(word)
            if key in used:
                return
            used.add(key)
            picks.append(word)
            variants = model.variants.get(key, [])
            available[variants] = False
            if variants:
                i = model.index.get(word, variants[0])
                np.maximum(redundancy, model.profiles @ model.profiles[i], out=redundancy)

        if retrieval:
            cosine = self.passages.cosine(weights, self.visible)
            if self.USE_TITLE_WINDOWS:
                title_slots = (retrieval + 1) // 2
                for word in self.title_ranking(state, cosine, used):
                    take(word)
                    if len(picks) == title_slots:
                        break
            if len(picks) < retrieval:
                for word in self.retrieval_ranking(weights, posterior, cosine, lengths):
                    take(word)
                    if len(picks) == retrieval:
                        break

        # Fill shortfalls with the cluster ranking. MMR [3] diversifies the
        # final exploratory guesses against the whole current batch.
        while len(picks) < k and available.any():
            scores = cluster if len(picks) < targeted else 0.5 * (gain - redundancy)
            take(model.words[np.argmax(np.where(available, scores, -np.inf))])
        return picks
