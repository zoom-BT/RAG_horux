"""
=== ÉTAPE 3 : CRÉER LES EMBEDDINGS ET LES STOCKER ===

C'EST QUOI UN EMBEDDING ?
→ C'est une façon de transformer du texte en une liste de nombres (un "vecteur").
  Exemple simplifié :
    "voiture"    → [0.8, 0.1, 0.9, 0.2, ...]
    "automobile" → [0.7, 0.1, 0.8, 0.3, ...]  ← très proche de "voiture" !
    "pizza"      → [0.1, 0.9, 0.2, 0.8, ...]  ← très différent

  Les textes qui parlent de sujets similaires ont des vecteurs proches.
  C'est comme ça qu'on retrouve les chunks pertinents pour une question !

C'EST QUOI CHROMADB ?
→ C'est une base de données spécialisée pour stocker des vecteurs.
  Elle sait faire des "recherches par similarité" très rapidement :
  "Donne-moi les 5 vecteurs les plus proches de celui-ci"

COMMENT ÇA MARCHE :
1. On charge les chunks depuis data/chunks/
2. Pour chaque chunk, on appelle l'API Gemini pour obtenir son embedding
3. On stocke le chunk + son embedding + ses métadonnées dans ChromaDB
4. ChromaDB sauvegarde tout sur le disque (dossier chroma_db/)
"""

import json
import sys
import io
import time
from google import genai
from dotenv import load_dotenv
import chromadb

# Forcer la sortie en UTF-8 sur Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import (
    CHUNKS_DIR,
    CHROMA_DIR,
    EMBEDDING_MODEL,
    COLLECTION_NAME,
)

# Charger les variables d'environnement depuis le fichier .env
load_dotenv()


def get_embeddings(client: genai.Client, texts: list[str]) -> list[list[float]]:
    """
    Transforme une liste de textes en embeddings via l'API Gemini.

    Args:
        client: Le client Gemini initialisé
        texts: Liste de textes à transformer

    Returns:
        Liste de vecteurs (chaque vecteur est une liste de floats)
    """
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
    )
    # result.embeddings est une liste d'objets, on extrait les valeurs
    return [e.values for e in result.embeddings]


def main():
    """Génère les embeddings et les stocke dans ChromaDB."""

    print("=" * 50)
    print("GÉNÉRATION DES EMBEDDINGS")
    print("=" * 50)

    # --- 1. Charger les chunks ---
    chunks_file = CHUNKS_DIR / "all_chunks.json"
    if not chunks_file.exists():
        print("Aucun chunk trouvé !")
        print("Lance d'abord : python 2_chunker.py")
        return

    with open(chunks_file, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Chunks chargés : {len(chunks)}")

    # --- 2. Initialiser le client Gemini ---
    gemini_client = genai.Client()
    print("Client Gemini initialisé ✓")

    # --- 3. Initialiser ChromaDB ---
    # PersistentClient = les données sont sauvegardées sur le disque
    # (pas perdues quand le script se termine)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # get_or_create_collection :
    #   - Si la collection existe déjà, on la récupère
    #   - Sinon, on la crée
    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "Contenu du site Horux ITS"},
    )

    # Si la collection a déjà des données, on la vide pour repartir à zéro
    if collection.count() > 0:
        print(f"Collection existante avec {collection.count()} entrées, remise à zéro...")
        chroma_client.delete_collection(COLLECTION_NAME)
        collection = chroma_client.create_collection(
            name=COLLECTION_NAME,
            metadata={"description": "Contenu du site Horux ITS"},
        )

    print("ChromaDB initialisé ✓")

    # --- 4. Générer les embeddings par lots (batch) ---
    # On envoie les textes par lots de 20 pour éviter de surcharger l'API
    BATCH_SIZE = 20

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]

        # Extraire les textes du batch
        texts = [c["text"] for c in batch]
        ids = [c["id"] for c in batch]
        metadatas = [c["metadata"] for c in batch]

        print(f"  Embedding batch {i // BATCH_SIZE + 1}/{(len(chunks) - 1) // BATCH_SIZE + 1}...")

        # Appeler l'API Gemini pour obtenir les embeddings
        embeddings = get_embeddings(gemini_client, texts)

        # Stocker dans ChromaDB
        # add() prend :
        #   - ids : identifiants uniques
        #   - embeddings : les vecteurs
        #   - documents : les textes originaux (pour les afficher plus tard)
        #   - metadatas : informations supplémentaires (URL source, etc.)
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        # Petite pause pour respecter la limite de l'API gratuite
        time.sleep(1)

    print(f"\n{'=' * 50}")
    print(f"Embeddings terminés !")
    print(f"  {collection.count()} vecteurs stockés dans ChromaDB")
    print(f"  Base sauvegardée dans : {CHROMA_DIR}")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
