# -*- coding: utf-8 -*-
"""
vectorizer.py — TF-IDF et SBERT
Amélioration : le TF-IDF utilise maintenant le texte preprocessé (preprocess())
               SBERT utilise le texte brut (il comprend la sémantique seul)
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import numpy as np
from parser import preprocess  # Amélioration 4

# ── TF-IDF avec texte preprocessé ────────────────────────────────────────────
def tfidf_scores(job_desc: str, cvs: dict) -> dict:
    """
    Calcule la similarité TF-IDF entre la fiche de poste et chaque CV.
    Utilise le texte preprocessé pour ignorer les mots vides.
    """
    noms = list(cvs.keys())

    # On applique le preprocessing avant vectorisation
    job_clean = preprocess(job_desc)
    cvs_clean = [preprocess(cv) for cv in cvs.values()]

    corpus = [job_clean] + cvs_clean

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    matrix = vectorizer.fit_transform(corpus)

    scores = cosine_similarity(matrix[0], matrix[1:]).flatten()
    return dict(zip(noms, scores.tolist()))


# ── SBERT avec texte brut ────────────────────────────────────────────────────
def sbert_scores(job_desc: str, cvs: dict) -> dict:
    """
    Calcule la similarité sémantique SBERT.
    On garde le texte brut : SBERT comprend le sens sans preprocessing.
    """
    noms = list(cvs.keys())
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    textes = [job_desc] + list(cvs.values())
    embeddings = model.encode(textes, convert_to_numpy=True)

    job_emb = embeddings[0].reshape(1, -1)
    cv_embs = embeddings[1:]

    scores = cosine_similarity(job_emb, cv_embs).flatten()
    return dict(zip(noms, scores.tolist()))
