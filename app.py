import io
import csv
from flask import Flask, render_template, request, jsonify, Response
import pandas as pd

import nlp_service
import db

app = Flask(__name__)
db.init_db()


# ---------- Pages ----------

@app.route("/")
def accueil():
    return render_template("index.html")


@app.route("/import")
def import_page():
    return render_template("import.html")


@app.route("/history")
def history_page():
    return render_template("history.html")


# ---------- API : CU-01 Analyser un texte libre ----------

@app.route("/api/analyze/text", methods=["POST"])
def analyze_text():
    data = request.get_json(force=True)
    texte = (data.get("texte") or "").strip()
    langue = data.get("langue", "auto")

    if not texte:
        return jsonify({"erreur": "Le champ texte est vide."}), 400

    res = nlp_service.analyser(texte, langue)
    analyse_id = db.creer_analyse("texte", res["langue"], texte)
    db.ajouter_resultat(analyse_id, texte, res)

    avertissement = None
    if len(texte.split()) < 4:
        avertissement = "Texte très court : le résultat peut être peu fiable."

    return jsonify({
        "analyse_id": analyse_id,
        "resultat": res,
        "avertissement": avertissement,
        "export_disponible": False,  # CU-01 : export désactivé
    })


# ---------- API : CU-02 Analyser un fichier CSV ----------

@app.route("/api/analyze/csv", methods=["POST"])
def analyze_csv():
    if "fichier" not in request.files:
        return jsonify({"erreur": "Aucun fichier reçu."}), 400
    fichier = request.files["fichier"]
    colonne = request.form.get("colonne")
    langue = request.form.get("langue", "auto")

    try:
        df = pd.read_csv(fichier)
    except Exception:
        try:
            fichier.stream.seek(0)
            df = pd.read_csv(fichier, encoding="latin-1")
        except Exception as e:
            return jsonify({"erreur": f"Fichier illisible : {e}"}), 400

    if df.empty:
        return jsonify({"erreur": "Le fichier CSV est vide."}), 400

    if not colonne or colonne not in df.columns:
        colonne = df.columns[0]

    analyse_id = db.creer_analyse("csv", langue, f"CSV: {fichier.filename}")

    resultats = []
    ignorees = 0
    for val in df[colonne].astype(str).tolist():
        texte = val.strip()
        if not texte or texte.lower() == "nan":
            ignorees += 1
            continue
        res = nlp_service.analyser(texte, langue)
        db.ajouter_resultat(analyse_id, texte, res)
        resultats.append({"texte": texte[:200], **res})

    stats = _agreger(resultats)

    return jsonify({
        "analyse_id": analyse_id,
        "resultats": resultats,
        "stats": stats,
        "lignes_ignorees": ignorees,
        "colonnes_disponibles": list(df.columns),
        "colonne_utilisee": colonne,
        "export_disponible": True,  # CU-02 : export activé
    })


@app.route("/api/csv/preview", methods=["POST"])
def csv_preview():
    """Renvoie juste les colonnes disponibles pour laisser l'utilisateur choisir."""
    if "fichier" not in request.files:
        return jsonify({"erreur": "Aucun fichier reçu."}), 400
    fichier = request.files["fichier"]
    try:
        df = pd.read_csv(fichier, nrows=5)
    except Exception as e:
        return jsonify({"erreur": str(e)}), 400
    return jsonify({"colonnes": list(df.columns)})


# ---------- API : CU-04 Visualiser (données pour Chart.js) ----------

def _agreger(resultats):
    total = len(resultats)
    pos = sum(1 for r in resultats if r["label"] == "positif")
    neg = sum(1 for r in resultats if r["label"] == "negatif")
    neu = sum(1 for r in resultats if r["label"] == "neutre")
    conf_moy = round(sum(r["score_confiance"] for r in resultats) / total, 1) if total else 0
    return {"total": total, "positif": pos, "negatif": neg, "neutre": neu,
             "confiance_moyenne": conf_moy}


@app.route("/api/visualize/<int:analyse_id>")
def visualize(analyse_id):
    resultats = db.get_resultats(analyse_id)
    if not resultats:
        return jsonify({"erreur": "Analyse introuvable."}), 404
    stats = _agreger(resultats)

    # nuage de mots simplifié : fréquence des mots (hors stopwords courts)
    stopwords = {"le", "la", "les", "de", "des", "un", "une", "et", "à", "the",
                 "is", "a", "an", "of", "to", "in", "on", "for", "que", "qui",
                 "ce", "et", "je", "tu", "il", "elle", "est", "pas", "avec"}
    freq = {}
    for r in resultats:
        for mot in r["contenu"].lower().split():
            mot = "".join(c for c in mot if c.isalpha())
            if len(mot) > 3 and mot not in stopwords:
                freq[mot] = freq.get(mot, 0) + 1
    top_mots = sorted(freq.items(), key=lambda x: -x[1])[:20]

    return jsonify({
        "analyse_id": analyse_id,
        "stats": stats,
        "top_mots": [{"mot": m, "freq": f} for m, f in top_mots],
        "resultats": resultats,
    })


# ---------- API : CU-05 Historique ----------

@app.route("/api/history")
def history():
    return jsonify(db.get_historique())


@app.route("/api/history/<int:analyse_id>", methods=["DELETE"])
def history_delete(analyse_id):
    db.supprimer_analyse(analyse_id)
    return "", 204


@app.route("/api/history/<int:analyse_id>")
def history_detail(analyse_id):
    analyse = db.get_analyse(analyse_id)
    if not analyse:
        return jsonify({"erreur": "Introuvable"}), 404
    resultats = db.get_resultats(analyse_id)
    return jsonify({"analyse": analyse, "resultats": resultats, "stats": _agreger(resultats)})


# ---------- API : CU-06 Exporter (CSV uniquement, texte libre exclu) ----------

@app.route("/api/export")
def export():
    analyse_id = request.args.get("analyse_id", type=int)
    analyse = db.get_analyse(analyse_id)
    if not analyse:
        return jsonify({"erreur": "Analyse introuvable."}), 404
    if analyse["source_type"] == "texte":
        return jsonify({"erreur": "Export non disponible pour une analyse de texte libre."}), 403

    resultats = db.get_resultats(analyse_id)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["texte", "label", "score_pos", "score_neg", "score_neutre", "score_confiance", "modele"])
    for r in resultats:
        writer.writerow([r["contenu"], r["label"], r["score_pos"], r["score_neg"],
                          r["score_neutre"], r["score_confiance"], r["modele"]])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment;filename=analyse_{analyse_id}.csv"}
    )


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
