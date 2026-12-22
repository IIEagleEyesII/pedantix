"""Agent d'exemple : montre l'interface attendue par evaluer.py, et joue au hasard.

À chaque manche, il propose k mots tirés au hasard parmi les mots des introductions de la
base qui ont la longueur d'un mot encore caché. Il ne tient compte ni des mots révélés, ni
des propositions proches, et ne fait aucune recherche dans la base. Il perd donc presque
toutes ses parties. Sans base (evaluer.py sans --base), il n'a aucun mot à proposer.
"""
from pedantix import *
import random
import re
from collections import defaultdict, Counter
import spacy
import numpy as np
from sklearn.cluster import KMeans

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
        #self.display_clusters()
        #V1
        self.ranking = sorted(
            self.ig,
            key=lambda word: (-self.ig[word], word)
        )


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
        Computes the embeddings of articles by computing the mean embeddings of its words
        returns the embedding matrix X and a pageid list st matrix[i] is the embedding of article i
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
        # Début d'une partie (facultatif). Ici, la graine du tirage est remise à zéro : le
        # résultat d'une partie ne dépend ni de l'ordre des parties, ni de --workers.
        self.rng = random.Random(0)

    def next_guesses(self, state, k):
        proposed = {answer["word"] for r in state["history"] for answer in r["answers"]}
        guesses = []
        for word in self.ranking:
            norm = normalize(word)

            if norm in proposed:
                continue

            guesses.append(word)
            proposed.add(norm)

            if len(guesses) == k:
                break

        return guesses
