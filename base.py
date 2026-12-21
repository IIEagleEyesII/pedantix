"""Base d'articles donnée aux agents : des passages d'articles de Wikipédia et leurs embeddings.

Format sur disque (un dossier) :
- passages.jsonl : un passage par ligne, {"pageid": ..., "title": ..., "section": ..., "text": ...},
  avec l'identifiant et le titre de l'article, la section ("Histoire > Antiquité" ; null pour
  l'introduction) et le texte (environ 180 mots) ;
- embeddings.npy (facultatif) : une ligne par passage, dans le même ordre, calculée avec le
  bi-encoder intfloat/multilingual-e5-small : texte du passage seul (sans titre ni section),
  précédé de "passage: ", coupé à 512 tokens, moyenne des vecteurs des tokens, vecteur
  normalisé (le produit scalaire est alors le cosinus). C'est ce que calcule
  sentence-transformers avec ce modèle. Une requête s'encode de la même façon, avec le préfixe
  "query: " (convention d'e5 pour les questions) :

      from sentence_transformers import SentenceTransformer
      model = SentenceTransformer("intfloat/multilingual-e5-small")
      query = model.encode("query: comment les plantes transforment la lumière en énergie")
      for i, score in base.search(query, top_k=10):
          print(score, base.passages[i]["title"])

Pendant une partie de validation, l'évaluateur masque l'article joué : ses passages
disparaissent de la base pour l'agent (itération, len, recherche, contains, pageids), sans rien
recalculer. base.passages et base.embeddings restent complets, pour que les numéros des
passages ne changent pas d'une partie à l'autre.
Un agent peut aussi construire ses propres index, par exemple des embeddings e5 calculés sur
un autre découpage des passages (par phrase) ou avec le titre de l'article devant chaque
passage. Il doit alors filtrer leurs résultats avec base.visible(i) (passage numéro i de la
base) ou base.contains(pageid) (article).
Les calculs faits à l'avance sur toute la base (fréquences des mots, par exemple) contiennent
l'article joué : en validation, le score est alors un peu optimiste.

FRWAC_PATH est le chemin du modèle word2vec frWaC (celui du TP1), l'un des modèles autorisés,
fourni dans data/modeles. Ce chemin reste valable à l'évaluation finale :

    from gensim.models import KeyedVectors
    from base import FRWAC_PATH
    wv = KeyedVectors.load_word2vec_format(str(FRWAC_PATH), binary=True)
"""
import json
from pathlib import Path

import numpy as np

FRWAC_PATH = Path(__file__).resolve().parent / "data" / "modeles" / "frWac_non_lem_no_postag_no_phrase_200_cbow_cut100.bin"


class Base:
    """Base d'articles. Attributs : passages (liste de dictionnaires, numérotés à partir de 0) et
    embeddings (tableau numpy, une ligne par passage, ou None), tous deux complets ; les méthodes
    ne voient que les passages visibles pendant la partie."""

    def __init__(self, passages, embeddings=None):
        if embeddings is not None and len(embeddings) != len(passages):
            raise ValueError(f"{len(embeddings)} embeddings pour {len(passages)} passages")
        self.passages = passages
        self.embeddings = embeddings
        self._pageids = np.array([p["pageid"] for p in passages], dtype=np.int64)
        self._articles = set(self._pageids.tolist())
        self._hidden = None        # identifiant de l'article masqué pendant la partie
        self._mask = None          # passages visibles (None : tous)
        self._visible = len(passages)

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        with open(directory / "passages.jsonl", encoding="utf-8") as f:
            passages = [json.loads(line) for line in f]
        emb_path = directory / "embeddings.npy"
        embeddings = np.load(emb_path, mmap_mode="r") if emb_path.exists() else None
        return cls(passages, embeddings)

    @classmethod
    def empty(cls):
        return cls([])

    @staticmethod
    def read_pageids(directory):
        """Identifiants des articles d'une base sur disque, sans garder les textes en mémoire."""
        with open(Path(directory) / "passages.jsonl", encoding="utf-8") as f:
            return {json.loads(line)["pageid"] for line in f}

    def pageids(self):
        """Identifiants des articles visibles pendant cette partie."""
        return self._articles - {self._hidden}

    # Réservé à l'évaluateur : masque un article pour la partie qui commence (None : aucun).
    def _set_hidden(self, pageid):
        self._hidden = pageid
        self._mask = None if pageid is None else self._pageids != pageid
        self._visible = len(self.passages) if self._mask is None else int(self._mask.sum())

    def visible(self, i):
        """Le passage numéro i est-il visible pendant cette partie ?"""
        return self._mask is None or bool(self._mask[i])

    def contains(self, pageid):
        """L'article est-il dans la base (et visible pendant cette partie) ?"""
        return pageid != self._hidden and pageid in self._articles

    def __len__(self):
        """Nombre de passages visibles."""
        return self._visible

    def __iter__(self):
        """Passages visibles, sous la forme (numéro, passage)."""
        for i, p in enumerate(self.passages):
            if self.visible(i):
                yield i, p

    def search(self, query_embedding, top_k=10):
        """Les top_k passages visibles les plus proches d'un embedding de requête normalisé (un
        seul vecteur), sous la forme [(numéro dans base.passages, score), ...], du plus proche au
        moins proche ; le score est le produit scalaire (le cosinus)."""
        if self.embeddings is None:
            raise ValueError("cette base n'a pas d'embeddings")
        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)   # (1, d) accepté
        if query.shape[0] != self.embeddings.shape[1]:
            raise ValueError(f"embedding de requête de taille {query.shape[0]}, au lieu de "
                             f"{self.embeddings.shape[1]} (un seul vecteur, calculé avec le modèle de la base)")
        scores = np.asarray(self.embeddings @ query)
        if self._mask is not None:
            scores = np.where(self._mask, scores, -np.inf)
        top_k = min(int(top_k), len(self))
        if top_k <= 0:
            return []
        best = np.argpartition(-scores, top_k - 1)[:top_k]
        best = best[np.argsort(-scores[best], kind="stable")]
        return [(int(i), float(scores[i])) for i in best]
