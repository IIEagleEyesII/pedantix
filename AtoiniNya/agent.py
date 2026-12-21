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
        self.nlp = spacy.load("fr_core_news_md", disable=["parser", "ner"]) #Lemmatization & POS
        self.df, self.articles = self.count_words(base)
        pageids, X = self.compute_article_embeddings(base)
        self.clusters = self.cluster_articles(pageids, X)

        print(X.shape)
        print(len(pageids))
        print(np.linalg.norm(X[0]))

    def count_words(self,base):
        #group words by article
        articles = defaultdict(set)
        titles = {}
        for _, passage in base:
            if passage["section"] is None:
                pageid = passage["pageid"]
                titles[pageid] = passage["title"]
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
        for pageid, vocabulary in articles.items():
            print(f"Article : {titles[pageid]}\n    Lemmes : {', '.join(sorted(vocabulary))}")
            print("||||||||||||||")
            df.update(vocabulary)

        """print("Number of articles:", len(articles))
        print("Vocabulary size:", len(df))
        print(df.most_common(50))"""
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
        # Longueur de chaque mot caché : une longueur fréquente est tirée plus souvent
        lengths = [t["length"] for t in state["tokens"] if t["type"] == "word" and "length" in t]
        lengths = [n for n in lengths if n in self.words]
        guesses = []
        # Un mot tiré peut déjà avoir été proposé : on en tire un autre, 10 k fois au plus
        for _ in range(10 * k):
            if len(guesses) == k or not lengths:
                break
            word = self.rng.choice(self.words[self.rng.choice(lengths)])
            if word not in proposed and word not in guesses:
                guesses.append(word)
        return guesses
