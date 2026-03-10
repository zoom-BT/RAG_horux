"""
=== ÉTAPE 4 : CHATBOT RAG INTERACTIF ===

C'est ici que tout s'assemble ! Voici le flux complet :

    Utilisateur pose une question
            ↓
    On transforme la question en embedding (vecteur)
            ↓
    On cherche les chunks les plus similaires dans ChromaDB
    (= les morceaux de texte qui parlent du même sujet)
            ↓
    On construit un prompt pour Gemini :
    "Voici du contexte : [chunks trouvés]. Réponds à : [question]"
            ↓
    Gemini génère une réponse basée sur le contexte
            ↓
    On affiche la réponse + les sources

C'EST QUOI LE "R" DE RAG ?
→ Retrieval = Récupération. On RÉCUPÈRE d'abord les informations pertinentes
  dans notre base, puis on les donne au LLM. Sans ça, le LLM inventerait
  des réponses (hallucinations). Avec le RAG, il répond à partir de VRAIS
  documents.
"""

import sys
import io
from google import genai
from dotenv import load_dotenv
import chromadb

# Forcer la sortie en UTF-8 sur Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from config import (
    CHROMA_DIR,
    EMBEDDING_MODEL,
    LLM_MODEL,
    COLLECTION_NAME,
    TOP_K,
)

load_dotenv()


def search_similar_chunks(
    collection, gemini_client: genai.Client, query: str, top_k: int
) -> dict:
    """
    Cherche les chunks les plus similaires à la question.

    1. Transforme la question en embedding
    2. Cherche les vecteurs les plus proches dans ChromaDB

    Args:
        collection: La collection ChromaDB
        gemini_client: Le client Gemini
        query: La question de l'utilisateur
        top_k: Nombre de résultats à retourner

    Returns:
        Résultats de ChromaDB (documents, métadonnées, distances)
    """
    # Transformer la question en embedding
    result = gemini_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=[query],
    )
    query_embedding = result.embeddings[0].values

    # Chercher dans ChromaDB les chunks les plus proches
    # ChromaDB calcule la "distance" entre le vecteur de la question
    # et tous les vecteurs stockés, puis retourne les plus proches
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    return results


def build_prompt(query: str, context_chunks: list[str], sources: list[dict]) -> str:
    """
    Construit le prompt à envoyer au LLM.

    On donne au LLM :
    - Un rôle (assistant Horux)
    - Le contexte (les chunks pertinents)
    - La question
    - Des instructions sur comment répondre
    """
    # Joindre tous les chunks en un seul texte de contexte
    context = "\n\n---\n\n".join(context_chunks)

    prompt = f"""Tu es un assistant virtuel pour Horux ITS, une entreprise spécialisée dans les solutions de mobilité urbaine intelligente.

Réponds à la question de l'utilisateur en te basant UNIQUEMENT sur le contexte fourni ci-dessous.
Si le contexte ne contient pas assez d'informations pour répondre, dis-le honnêtement.
Réponds en français, de manière claire et professionnelle.

=== CONTEXTE (extrait du site horux-its.com) ===
{context}
=== FIN DU CONTEXTE ===

Question : {query}

Réponse :"""

    return prompt


def chat(collection, gemini_client: genai.Client):
    """Boucle de chat interactive."""

    print("\n" + "=" * 50)
    print("CHATBOT RAG - HORUX ITS")
    print("=" * 50)
    print("Pose tes questions sur Horux ITS !")
    print("Tape 'quit' pour quitter.\n")

    while True:
        # Lire la question de l'utilisateur
        query = input("Toi > ").strip()

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("Au revoir !")
            break

        # --- ÉTAPE R (Retrieval) : Récupérer les chunks pertinents ---
        print("\n🔍 Recherche dans la base de connaissances...")
        results = search_similar_chunks(collection, gemini_client, query, TOP_K)

        chunks = results["documents"][0]       # Les textes des chunks trouvés
        metadatas = results["metadatas"][0]     # Les métadonnées (URL source, etc.)
        distances = results["distances"][0]     # Les distances (plus c'est petit, plus c'est similaire)

        # --- ÉTAPE A (Augmented) : Construire le prompt enrichi ---
        prompt = build_prompt(query, chunks, metadatas)

        # --- ÉTAPE G (Generation) : Générer la réponse ---
        print("💬 Génération de la réponse...\n")
        response = gemini_client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
        )

        # Afficher la réponse
        print(f"Horux Bot > {response.text}")

        # Afficher les sources utilisées
        print("\n📚 Sources utilisées :")
        seen_urls = set()
        for meta, dist in zip(metadatas, distances):
            url = meta["source_url"]
            if url not in seen_urls:
                seen_urls.add(url)
                # La distance est inversée : plus petit = plus pertinent
                print(f"  - {url} (similarité: {1 - dist:.2%})")
        print()


def main():
    """Point d'entrée principal."""

    # --- Initialiser ChromaDB ---
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    try:
        collection = chroma_client.get_collection(name=COLLECTION_NAME)
    except Exception:
        print("Base de données vide !")
        print("Lance d'abord :")
        print("  1. python 1_scraper.py")
        print("  2. python 2_chunker.py")
        print("  3. python 3_embedder.py")
        return

    print(f"Base chargée : {collection.count()} chunks disponibles")

    # --- Initialiser Gemini ---
    gemini_client = genai.Client()

    # --- Lancer le chat ---
    chat(collection, gemini_client)


if __name__ == "__main__":
    main()
