# -*- coding: utf-8 -*-
"""
app.py — RecrutAI : Interface Streamlit améliorée
Améliorations intégrées :
  1. Support PDF (pdfplumber)
  2. Upload de fichiers directement dans l'interface (st.file_uploader)
  3. Fix du bug score chatbot (extraction AVANT st.rerun)
  4. Preprocessing du texte (via parser.preprocess)
  5. Export rapport PDF (reportlab)
"""

import sys, re, io
sys.path.insert(0, "src")

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

from parser import load_uploaded_file, load_file, load_all_cvs, preprocess
from chatbot import chat, reset_history, extract_score

# ── Config page ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="RecrutAI", page_icon="🤖", layout="wide")
st.title("🤖 RecrutAI — Système de filtrage automatique des candidatures")

# ── Fonctions utilitaires ─────────────────────────────────────────────────────
def normalize(scores: np.ndarray) -> np.ndarray:
    """Normalise un tableau de scores entre 0 et 1 (min-max)."""
    mn, mx = scores.min(), scores.max()
    return (scores - mn) / (mx - mn) if mx != mn else np.ones_like(scores)

def score_cvs(job_desc: str, cvs: dict) -> dict:
    """
    Calcule TF-IDF et SBERT pour chaque CV.
    Amélioration : TF-IDF utilise le texte preprocessé.
    """
    noms = list(cvs.keys())

    # ── TF-IDF sur texte preprocessé (Amélioration 4) ──
    job_clean  = preprocess(job_desc)
    cvs_clean  = [preprocess(cv) for cv in cvs.values()]
    corpus_tfidf = [job_clean] + cvs_clean

    vec    = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    matrix = vec.fit_transform(corpus_tfidf)
    tfidf  = cosine_similarity(matrix[0], matrix[1:]).flatten()

    # ── SBERT sur texte brut (comprend le sens sans preprocessing) ──
    corpus_sbert = [job_desc] + list(cvs.values())
    model  = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    embs   = model.encode(corpus_sbert)
    sbert  = cosine_similarity(embs[0:1], embs[1:]).flatten()

    return {
        noms[i]: {
            "tfidf": round(float(tfidf[i]), 3),
            "sbert": round(float(sbert[i]), 3),
        }
        for i in range(len(noms))
    }

# ── Export rapport PDF (Amélioration 5) ──────────────────────────────────────
def generate_pdf_report(scores: dict, seuil: float, chat_scores: dict) -> bytes:
    """Génère un rapport PDF avec reportlab et retourne les bytes."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.platypus import (SimpleDocTemplate, Table, TableStyle,
                                        Paragraph, Spacer)
        from reportlab.lib.styles import getSampleStyleSheet
    except ImportError:
        return None

    buffer = io.BytesIO()
    doc    = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story  = []

    story.append(Paragraph("RecrutAI — Rapport de présélection", styles["Title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"Seuil de présélection : {seuil}", styles["Normal"]))
    story.append(Spacer(1, 12))

    # Tableau des scores
    data = [["Candidat", "TF-IDF", "SBERT", "Score entretien", "Score final", "Décision"]]
    for nom, s in sorted(scores.items(), key=lambda x: x[1]["sbert"], reverse=True):
        score_chat = chat_scores.get(nom, None)
        if score_chat is not None:
            score_final = round(0.4 * s["sbert"] + 0.6 * score_chat, 3)
        else:
            score_final = s["sbert"]
            score_chat  = "—"

        decision = "✅ Recommandé" if score_final >= 0.6 else (
                   "✅ Présélectionné" if s["sbert"] >= seuil else "❌ Rejeté")
        data.append([nom, s["tfidf"], s["sbert"], score_chat, score_final, decision])

    table = Table(data, colWidths=[100, 60, 60, 90, 80, 100])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#2E86AB")),
        ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
        ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
        ("ALIGN",      (0,0), (-1,-1), "CENTER"),
        ("GRID",       (0,0), (-1,-1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F0F4F8")]),
    ]))
    story.append(table)
    doc.build(story)
    return buffer.getvalue()

# ═══════════════════════════════════════════════════════════════════════════════
# ── SIDEBAR ───────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("⚙️ Configuration")
    seuil = st.slider("Seuil de présélection", 0.0, 1.0, 0.4, 0.05)
    st.markdown("---")

    # ── Amélioration 2 : Upload de la fiche de poste ──────────────────────────
    st.subheader("📄 Fiche de poste")
    job_upload = st.file_uploader(
        "Uploader la fiche de poste (.txt ou .pdf)",
        type=["txt", "pdf"],
        key="job_upload"
    )

    # ── Amélioration 2 : Upload des CV ───────────────────────────────────────
    st.subheader("📂 CV des candidats")
    cv_uploads = st.file_uploader(
        "Uploader les CV (.txt ou .pdf — plusieurs fichiers acceptés)",
        type=["txt", "pdf"],
        accept_multiple_files=True,
        key="cv_uploads"
    )

    use_default = st.checkbox("Utiliser les CV du dossier data/cvs/", value=True)

    st.markdown("---")
    if st.button("🔍 Analyser les CV", type="primary"):
        # Chargement fiche de poste
        if job_upload:
            job_desc = load_uploaded_file(job_upload)
        else:
            try:
                job_desc = load_file("data/job_desc.txt")
            except FileNotFoundError:
                st.error("Fiche de poste introuvable. Veuillez l'uploader.")
                st.stop()

        # Chargement des CV
        cvs = {}
        if cv_uploads:
            for f in cv_uploads:
                cvs[f.name.rsplit(".", 1)[0]] = load_uploaded_file(f)
        if use_default:
            try:
                cvs.update(load_all_cvs("data/cvs"))
            except Exception:
                pass

        if not cvs:
            st.error("Aucun CV chargé. Uploadez des CV ou cochez 'Utiliser les CV du dossier'.")
            st.stop()

        with st.spinner("⏳ Analyse en cours (TF-IDF + SBERT)..."):
            st.session_state["scores"]   = score_cvs(job_desc, cvs)
            st.session_state["cvs"]      = cvs
            st.session_state["job_desc"] = job_desc
            st.session_state.setdefault("chat_scores", {})
        st.success(f"✅ {len(cvs)} CV analysés !")

# ═══════════════════════════════════════════════════════════════════════════════
# ── ONGLETS ───────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs(["📊 Filtrage CV", "💬 Entretien Chatbot", "📄 Rapport PDF"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 : Résultats scoring
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    if "scores" not in st.session_state:
        st.info("👈 Uploadez les fichiers puis cliquez sur 'Analyser les CV'.")
    else:
        scores   = st.session_state["scores"]
        job_desc = st.session_state["job_desc"]

        with st.expander("📋 Fiche de poste chargée"):
            st.text(job_desc[:1000] + ("..." if len(job_desc) > 1000 else ""))

        st.subheader("Résultats du scoring")
        selectionnes = []
        for nom, s in sorted(scores.items(), key=lambda x: x[1]["sbert"], reverse=True):
            statut = "✅ Présélectionné" if s["sbert"] >= seuil else "❌ Rejeté"
            if s["sbert"] >= seuil:
                selectionnes.append(nom)
            col1, col2, col3, col4 = st.columns([2, 1, 1, 2])
            col1.write(f"**{nom}**")
            col2.metric("TF-IDF", s["tfidf"])
            col3.metric("SBERT",  s["sbert"])
            col4.write(statut)

        st.markdown("---")
        st.success(f"**{len(selectionnes)} candidat(s) présélectionné(s) :** {', '.join(selectionnes)}")

        # Graphique
        st.subheader("Comparaison TF-IDF vs SBERT")
        noms_  = list(scores.keys())
        tfidf_ = [scores[n]["tfidf"] for n in noms_]
        sbert_ = [scores[n]["sbert"] for n in noms_]
        x      = np.arange(len(noms_))
        width  = 0.35

        fig, ax = plt.subplots(figsize=(9, 4))
        bars1 = ax.bar(x - width/2, tfidf_, width, label="TF-IDF", color="#4C9BE8")
        bars2 = ax.bar(x + width/2, sbert_,  width, label="SBERT",  color="#2ECC71")
        ax.axhline(y=seuil, color="red", linestyle="--", linewidth=1.2,
                   label=f"Seuil ({seuil})")
        for bar in list(bars1) + list(bars2):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.01,
                    f"{bar.get_height():.2f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(noms_, rotation=15)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Score normalisé (0–1)")
        ax.set_title("Scores de similarité par candidat")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 : Chatbot
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    if "scores" not in st.session_state:
        st.info("Lancez d'abord l'analyse des CV.")
    else:
        scores = st.session_state["scores"]
        cvs    = st.session_state["cvs"]
        selectionnes = [n for n, s in scores.items() if s["sbert"] >= seuil]

        if not selectionnes:
            st.warning("Aucun candidat présélectionné. Baissez le seuil dans la sidebar.")
        else:
            candidat = st.selectbox("Choisir un candidat", selectionnes)

            if st.button("▶️ Démarrer / Réinitialiser l'entretien"):
                st.session_state["history"]  = reset_history()
                st.session_state["candidat"] = candidat
                # Réinitialiser le score chatbot pour ce candidat
                st.session_state.setdefault("chat_scores", {})
                st.session_state["chat_scores"].pop(candidat, None)

            if "history" in st.session_state:
                for msg in st.session_state["history"]:
                    role = "🤖 Recruteur IA" if msg["role"] == "assistant" else f"👤 {candidat}"
                    st.markdown(f"**{role}** : {msg['content']}")

                # Premier message automatique
                if len(st.session_state["history"]) == 0:
                    with st.spinner("Le recruteur prépare la première question..."):
                        premiere = chat([], cvs[candidat], st.session_state["job_desc"])
                    st.session_state["history"].append({"role": "assistant", "content": premiere})
                    st.rerun()

                # Saisie du candidat
                reponse = st.chat_input("Votre réponse...")
                if reponse:
                    st.session_state["history"].append({"role": "user", "content": reponse})

                    with st.spinner("..."):
                        bot_reply = chat(
                            st.session_state["history"],
                            cvs[candidat],
                            st.session_state["job_desc"]
                        )

                    st.session_state["history"].append({"role": "assistant", "content": bot_reply})

                    # ── Amélioration 3 : Fix bug — extraction du score AVANT st.rerun() ──
                    score_chat = extract_score(bot_reply)
                    if score_chat is not None:
                        st.session_state.setdefault("chat_scores", {})
                        st.session_state["chat_scores"][candidat] = score_chat
                        score_cv    = scores[candidat]["sbert"]
                        score_final = round(0.4 * score_cv + 0.6 * score_chat, 3)
                        st.session_state["score_final"] = score_final

                    st.rerun()  # ← le rerun se fait APRÈS avoir sauvegardé le score

            # Affichage score final
            if "score_final" in st.session_state and "chat_scores" in st.session_state:
                if candidat in st.session_state.get("chat_scores", {}):
                    st.markdown("---")
                    score_chat  = st.session_state["chat_scores"][candidat]
                    score_cv    = scores[candidat]["sbert"]
                    score_final = round(0.4 * score_cv + 0.6 * score_chat, 3)

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Score CV (SBERT)", score_cv)
                    col2.metric("Score entretien (/10)", f"{int(score_chat * 10)}/10")
                    col3.metric("Score final combiné", score_final)

                    if score_final >= 0.6:
                        st.success("🎉 Candidat recommandé pour un entretien humain !")
                    else:
                        st.warning("❌ Candidat non retenu après entretien.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 : Export Rapport PDF (Amélioration 5)
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    if "scores" not in st.session_state:
        st.info("Lancez d'abord l'analyse des CV.")
    else:
        st.subheader("📄 Exporter le rapport de présélection")
        st.write("Le rapport PDF contient les scores TF-IDF, SBERT, les scores d'entretien et la décision finale pour chaque candidat.")

        if st.button("📥 Générer le rapport PDF"):
            chat_scores = st.session_state.get("chat_scores", {})
            pdf_bytes   = generate_pdf_report(st.session_state["scores"], seuil, chat_scores)

            if pdf_bytes is None:
                st.error("reportlab n'est pas installé. Lance : pip install reportlab")
            else:
                st.download_button(
                    label="⬇️ Télécharger le rapport PDF",
                    data=pdf_bytes,
                    file_name="rapport_recrutai.pdf",
                    mime="application/pdf"
                )
                st.success("Rapport généré avec succès !")
