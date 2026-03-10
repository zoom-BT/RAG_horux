"""
Configuration centralisée du projet RAG.
Tous les paramètres sont ici pour pouvoir les modifier facilement.
"""

import os
from pathlib import Path

# === CHEMINS ===
# Path(__file__).parent = le dossier où se trouve ce fichier (RAG/)
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"          # Pages scrapées en JSON
CHUNKS_DIR = DATA_DIR / "chunks"    # Texte découpé en morceaux
CHROMA_DIR = BASE_DIR / "chroma_db" # Base de données vectorielle

# === SCRAPING ===
# Liste des pages à scraper sur le site Horux
URLS_TO_SCRAPE = [
    "https://www.horux-its.com/",
    "https://www.horux-its.com/product",
    "https://www.horux-its.com/services",
    "https://www.horux-its.com/thot",
    "https://www.horux-its.com/equipementITS",
    "https://www.horux-its.com/contact",
    "https://www.horux-its.com/blog",
]

# Temps d'attente (en ms) après le chargement de la page
# Les SPA ont besoin de temps pour charger le contenu via JavaScript
SCRAPE_WAIT_MS = 5000

# === CHUNKING (découpage du texte) ===
# Taille maximale d'un chunk en caractères
# 500 caractères ≈ 3-4 phrases → assez court pour être précis,
# assez long pour garder du contexte
CHUNK_SIZE = 500

# Chevauchement entre chunks en caractères
# Permet de ne pas "couper" une idée entre deux chunks
CHUNK_OVERLAP = 100

# === EMBEDDINGS & LLM ===
# Modèle d'embedding Google (transforme du texte en vecteurs)
EMBEDDING_MODEL = "models/gemini-embedding-001"

# Modèle LLM Google (génère les réponses)
LLM_MODEL = "gemini-2.5-flash"

# Nombre de chunks à récupérer pour répondre à une question
TOP_K = 5

# === CHROMADB ===
# Nom de la collection dans ChromaDB (comme un nom de "table")
COLLECTION_NAME = "horux_website"

# === MLFLOW ===
# Nom de l'experience MLflow (regroupe tous les "runs" d'evaluation)
MLFLOW_EXPERIMENT_NAME = "horux_rag_evaluation"
# Dossier ou MLflow stocke ses donnees (local, pas de serveur)
MLFLOW_TRACKING_DIR = BASE_DIR / "mlruns"
