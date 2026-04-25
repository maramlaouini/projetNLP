# -*- coding: utf-8 -*-
"""
chatbot.py — Chatbot recruteur IA via Groq + LLaMA 3.3 70B
Amélioration : extraction robuste du score /10 directement dans ce module
"""

import os
import re
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def build_system_prompt(cv_text: str, job_desc: str) -> str:
    return f"""Tu es un recruteur IA professionnel. Tu mènes un entretien
présélectif en français pour le poste suivant :

FICHE DE POSTE :
{job_desc}

CV DU CANDIDAT :
{cv_text}

Instructions :
- Pose UNE seule question à la fois, courte et précise. N'en pose jamais deux dans le même message.
- Commence par te présenter et poser une question d'échauffement concernant le parcours.
- Concentre-toi sur les points faibles ou manquants du CV par rapport au poste.
- Tu dois évaluer le candidat en lui posant au total 4 à 5 questions.
- LORSQUE le candidat a répondu à ta dernière question, ton message final NE DOIT PLUS contenir de question.
- Ce message final doit OBLIGATOIREMENT inclure une ligne structurée exactement ainsi :
  SCORE FINAL : X/10
  (où X est ta note sur 10 basée sur les réponses).
- Reste professionnel, bienveillant et concis.
- Réponds TOUJOURS en français."""


def chat(history: list, cv_text: str, job_desc: str) -> str:
    """Envoie l'historique + le système prompt à l'API Groq et retourne la réponse."""
    system_prompt = build_system_prompt(cv_text, job_desc)
    messages = [{"role": "system", "content": system_prompt}] + history

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        temperature=0.7,
        max_tokens=300
    )
    return response.choices[0].message.content


def extract_score(bot_reply: str) -> float | None:
    """
    Amélioration Fix bug : Extrait le score /10 depuis la réponse du chatbot.
    Cherche des patterns comme 'SCORE FINAL : 7/10' ou '8/10' ou '7 / 10'.
    Retourne un float entre 0 et 1, ou None si pas trouvé.
    """
    # Pattern principal : "SCORE FINAL : 7/10"
    match = re.search(r'SCORE\s+FINAL\s*:\s*(\d+)\s*/\s*10', bot_reply, re.IGNORECASE)
    if match:
        return int(match.group(1)) / 10

    # Pattern fallback : n'importe quel "X/10" dans le texte
    match = re.search(r'\b([0-9]|10)\s*/\s*10\b', bot_reply)
    if match:
        return int(match.group(1)) / 10

    return None  # Pas encore de score dans cette réponse


def reset_history() -> list:
    return []
