import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "sentiments.db")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS analyse (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        source_type TEXT NOT NULL,      -- 'texte' | 'csv'
        langue TEXT NOT NULL,
        texte_apercu TEXT
    );

    CREATE TABLE IF NOT EXISTS resultat (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        analyse_id INTEGER NOT NULL,
        contenu TEXT NOT NULL,
        label TEXT NOT NULL,
        score_pos REAL,
        score_neg REAL,
        score_neutre REAL,
        score_confiance REAL,
        modele TEXT,
        FOREIGN KEY (analyse_id) REFERENCES analyse(id)
    );
    """)
    conn.commit()
    conn.close()


def creer_analyse(source_type, langue, texte_apercu=""):
    conn = get_db()
    cur = conn.execute(
        "INSERT INTO analyse (created_at, source_type, langue, texte_apercu) VALUES (?, ?, ?, ?)",
        (datetime.utcnow().isoformat(), source_type, langue, texte_apercu[:120])
    )
    conn.commit()
    analyse_id = cur.lastrowid
    conn.close()
    return analyse_id


def ajouter_resultat(analyse_id, contenu, res):
    conn = get_db()
    conn.execute(
        """INSERT INTO resultat
           (analyse_id, contenu, label, score_pos, score_neg, score_neutre, score_confiance, modele)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (analyse_id, contenu[:500], res["label"], res["score_pos"], res["score_neg"],
         res["score_neutre"], res["score_confiance"], res["modele"])
    )
    conn.commit()
    conn.close()


def get_resultats(analyse_id):
    conn = get_db()
    rows = conn.execute("SELECT * FROM resultat WHERE analyse_id = ?", (analyse_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_analyse(analyse_id):
    conn = get_db()
    row = conn.execute("SELECT * FROM analyse WHERE id = ?", (analyse_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_historique(limit=50):
    conn = get_db()
    rows = conn.execute(
        """SELECT a.*,
                  COUNT(r.id) as nb_resultats,
                  SUM(CASE WHEN r.label='positif' THEN 1 ELSE 0 END) as nb_pos,
                  SUM(CASE WHEN r.label='negatif' THEN 1 ELSE 0 END) as nb_neg,
                  SUM(CASE WHEN r.label='neutre' THEN 1 ELSE 0 END) as nb_neu
           FROM analyse a LEFT JOIN resultat r ON r.analyse_id = a.id
           GROUP BY a.id ORDER BY a.id DESC LIMIT ?""",
        (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def supprimer_analyse(analyse_id):
    conn = get_db()
    conn.execute("DELETE FROM resultat WHERE analyse_id = ?", (analyse_id,))
    conn.execute("DELETE FROM analyse WHERE id = ?", (analyse_id,))
    conn.commit()
    conn.close()
