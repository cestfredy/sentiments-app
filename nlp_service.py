"""
Moteur d'analyse de sentiments.
- Anglais : VADER (lexicon-based, rapide, pas de GPU)
- Français : lexique de mots positifs/négatifs pondérés (léger, pas de téléchargement de modèle)

NB: CamemBERT (transformer HuggingFace) a été remplacé par un lexique FR
pour permettre un déploiement en moins d'une heure sans dépendances lourdes
(le modèle CamemBERT pèse plusieurs centaines de Mo et nécessite un temps de
chargement/téléchargement incompatible avec le délai). Ce choix pourra être
révisé en Sprint 2 comme évolution du projet.
"""
import re
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_vader = SentimentIntensityAnalyzer()

# Lexique FR minimal (mots -> poids). Volontairement compact mais couvrant
# les termes les plus fréquents dans les publications de réseaux sociaux.
FR_POS = {
    "bien": 1, "bon": 1.5, "bonne": 1.5, "excellent": 3, "excellente": 3,
    "super": 2, "genial": 2.5, "génial": 2.5, "top": 1.5, "parfait": 2.5,
    "parfaite": 2.5, "merci": 1, "content": 1.5, "contente": 1.5,
    "heureux": 2, "heureuse": 2, "aime": 2, "adore": 2.5, "magnifique": 2.5,
    "incroyable": 2, "formidable": 2.5, "agreable": 1.5, "agréable": 1.5,
    "sympa": 1.5, "cool": 1.5, "bravo": 2, "reussi": 2, "réussi": 2,
    "meilleur": 1.5, "meilleure": 1.5, "positif": 1.5, "positive": 1.5,
    "belle": 1.5, "beau": 1.5, "efficace": 1.5, "utile": 1, "recommande": 1.5,
}
FR_NEG = {
    "mauvais": -1.5, "mauvaise": -1.5, "nul": -2, "nulle": -2, "horrible": -3,
    "terrible": -2.5, "deteste": -2.5, "déteste": -2.5, "triste": -1.5,
    "decu": -2, "déçu": -2, "decue": -2, "déçue": -2, "probleme": -1,
    "problème": -1, "pire": -2.5, "catastrophe": -3, "honte": -2,
    "colere": -2, "colère": -2, "fache": -1.5, "fâché": -1.5, "affreux": -2.5,
    "decevant": -2, "décevant": -2, "inutile": -1.5, "erreur": -1,
    "negatif": -1.5, "négatif": -1.5, "arnaque": -2.5, "scandaleux": -2.5,
    "jamais": -1, "probleme": -1, "casse": -1, "cassé": -1, "panne": -1.5,
    "lent": -1, "cher": -0.5, "decoit": -2, "déçoit": -2,
}
NEGATIONS_FR = {"ne", "n", "pas", "jamais", "aucun", "aucune", "rien", "sans", "plus"}


def _score_fr(text: str) -> dict:
    """Score un texte français avec le lexique, retourne un dict compatible
    avec le format VADER (pos, neg, neu, compound)."""
    tokens = re.findall(r"[a-zàâäéèêëïîôöùûüç]+", text.lower())
    raw_score = 0.0
    pos_hits = 0
    neg_hits = 0
    for i, tok in enumerate(tokens):
        weight = FR_POS.get(tok, 0) or FR_NEG.get(tok, 0)
        if weight == 0:
            continue
        # inversion si négation dans les 2 mots avant OU après (couvre "n'aime", "aime pas")
        window = tokens[max(0, i - 2):i] + tokens[i + 1:i + 3]
        if any(w in NEGATIONS_FR for w in window):
            weight = -weight
        raw_score += weight
        if weight > 0:
            pos_hits += 1
        elif weight < 0:
            neg_hits += 1

    # normalisation approximative type VADER (-1 à 1)
    compound = max(-1.0, min(1.0, raw_score / max(3.0, len(tokens) ** 0.5)))
    total_hits = pos_hits + neg_hits
    if total_hits == 0:
        pos, neg, neu = 0.0, 0.0, 1.0
    else:
        pos = pos_hits / max(len(tokens), 1)
        neg = neg_hits / max(len(tokens), 1)
        neu = max(0.0, 1.0 - pos - neg)
    return {"pos": round(pos, 3), "neg": round(neg, 3), "neu": round(neu, 3),
            "compound": round(compound, 3)}


def detecter_langue(text: str) -> str:
    """Détection simpliste FR/EN basée sur des mots-outils fréquents."""
    fr_markers = {"le", "la", "les", "un", "une", "des", "et", "est", "je",
                  "tu", "il", "elle", "nous", "vous", "ce", "cette", "pas",
                  "avec", "pour", "dans", "que", "qui", "sur"}
    en_markers = {"the", "is", "and", "you", "this", "that", "with", "for",
                  "are", "was", "have", "not", "on", "it", "in", "to"}
    tokens = set(re.findall(r"[a-zA-Z]+", text.lower()))
    fr_score = len(tokens & fr_markers)
    en_score = len(tokens & en_markers)
    return "fr" if fr_score >= en_score else "en"


def analyser(texte: str, langue: str = "auto") -> dict:
    """Analyse un texte et retourne le résultat standardisé.

    Retourne: {label, score_pos, score_neg, score_neutre, score_confiance,
               modele, langue}
    """
    if langue == "auto" or not langue:
        langue = detecter_langue(texte)

    if langue == "fr":
        scores = _score_fr(texte)
        modele = "Lexique-FR"
    else:
        scores = _vader.polarity_scores(texte)
        modele = "VADER"

    compound = scores["compound"]
    if compound >= 0.05:
        label = "positif"
    elif compound <= -0.05:
        label = "negatif"
    else:
        label = "neutre"

    confiance = round(min(abs(compound) * 100 + 40, 99.0), 1) if compound != 0 else 50.0

    return {
        "label": label,
        "score_pos": scores["pos"],
        "score_neg": scores["neg"],
        "score_neutre": scores["neu"],
        "score_confiance": confiance,
        "modele": modele,
        "langue": langue,
    }
