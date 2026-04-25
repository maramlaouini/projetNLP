# -*- coding: utf-8 -*-
"""
parser.py — Chargement des CV (.txt et .pdf) + Preprocessing du texte
Améliorations :
  1. Support PDF via pdfplumber
  2. Preprocessing : minuscules, suppression ponctuation, stopwords
"""

import re
from pathlib import Path

# ── Stopwords français simples ────────────────────────────────────────────────
STOPWORDS_FR = {
    "le","la","les","de","du","des","un","une","et","en","au","aux","est","sont",
    "a","à","par","pour","sur","sous","dans","avec","que","qui","se","je","tu",
    "il","elle","nous","vous","ils","elles","ce","cet","cette","ces","mon","ma",
    "mes","ton","ta","tes","son","sa","ses","ou","où","mais","donc","or","ni",
    "car","ne","pas","plus","très","bien","aussi","même","tout","toute","tous",
    "toutes","lors","après","avant","entre","dont","leur","leurs","y","été",
    "être","avoir","faire","comme","si","quand","puis","lors","via","chez",
}

# ── Lecture PDF ───────────────────────────────────────────────────────────────
def load_pdf(filepath: str) -> str:
    """Extrait le texte d'un fichier PDF page par page avec pdfplumber."""
    try:
        import pdfplumber
    except ImportError:
        raise ImportError("Installe pdfplumber : pip install pdfplumber")

    text_pages = []
    with pdfplumber.open(filepath) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text_pages.append(t)
    return "\n".join(text_pages).strip()

# ── Lecture TXT ───────────────────────────────────────────────────────────────
def load_txt(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read().strip()

# ── Lecture universelle ───────────────────────────────────────────────────────
def load_file(filepath: str) -> str:
    """Détecte l'extension et appelle la bonne fonction."""
    path = Path(filepath)
    if path.suffix.lower() == ".pdf":
        return load_pdf(filepath)
    elif path.suffix.lower() == ".txt":
        return load_txt(filepath)
    else:
        raise ValueError(f"Format non supporté : {path.suffix}")

# ── Chargement de tous les CV d'un dossier ────────────────────────────────────
def load_all_cvs(cv_dir: str) -> dict:
    """Parcourt un dossier et charge tous les .txt ET .pdf."""
    cvs = {}
    folder = Path(cv_dir)
    for path in sorted(folder.glob("*")):
        if path.suffix.lower() in (".txt", ".pdf"):
            cvs[path.stem] = load_file(str(path))
    return cvs

# ── Chargement depuis des fichiers uploadés (Streamlit) ──────────────────────
def load_uploaded_file(uploaded_file) -> str:
    """Lit un fichier uploadé via st.file_uploader (BytesIO). Supporte .txt et .pdf."""
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        try:
            import pdfplumber
            import io
            with pdfplumber.open(io.BytesIO(uploaded_file.read())) as pdf:
                pages = [p.extract_text() or "" for p in pdf.pages]
            return "\n".join(pages).strip()
        except ImportError:
            raise ImportError("Installe pdfplumber : pip install pdfplumber")
    else:
        return uploaded_file.read().decode("utf-8").strip()

# ── Amélioration 4 : Preprocessing du texte ──────────────────────────────────
def preprocess(text: str) -> str:
    """
    Nettoie le texte pour améliorer la vectorisation TF-IDF.
    Étapes : minuscules → suppression ponctuation → suppression stopwords
    """
    text = text.lower()
    text = re.sub(r"[^a-zàâäéèêëîïôùûüç\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS_FR and len(t) > 2]
    return " ".join(tokens)
