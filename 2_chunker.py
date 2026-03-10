"""
=== ÉTAPE 2 : DÉCOUPER LE TEXTE EN CHUNKS ===

POURQUOI découper le texte ?
→ Les modèles d'embedding fonctionnent mieux sur des morceaux courts.
  Un texte de 10 000 caractères donne un vecteur "moyen" peu précis.
  Un texte de 500 caractères donne un vecteur plus ciblé.

  Imagine : si on te demande "Qu'est-ce que THOT ?", tu veux retrouver
  le PARAGRAPHE qui parle de THOT, pas la PAGE ENTIÈRE.

COMMENT ÇA MARCHE :
1. On charge chaque fichier JSON scrapé
2. On coupe le texte en morceaux de ~500 caractères
3. On utilise un "overlap" (chevauchement) de 100 caractères entre les chunks
   pour ne pas couper une phrase en plein milieu
4. Chaque chunk garde les métadonnées (d'où il vient)
5. On sauvegarde le tout dans data/chunks/

SCHÉMA :
    Texte original :   [==========A==========][==========B==========][====C====]
    Avec overlap :     [==========A======]
                                   [======B==========]
                                                [=====C====]
    → Les zones qui se chevauchent assurent la continuité du sens
"""

import json
from config import RAW_DIR, CHUNKS_DIR, CHUNK_SIZE, CHUNK_OVERLAP


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Découpe un texte en morceaux avec chevauchement.

    Args:
        text: Le texte complet à découper
        chunk_size: Taille max de chaque morceau (en caractères)
        overlap: Nombre de caractères de chevauchement entre morceaux

    Returns:
        Liste de morceaux de texte
    """
    chunks = []
    start = 0

    while start < len(text):
        # Prendre un morceau de chunk_size caractères à partir de "start"
        end = start + chunk_size
        chunk = text[start:end]

        # Ne garder que les chunks non vides
        if chunk.strip():
            chunks.append(chunk.strip())

        # Avancer de (chunk_size - overlap) caractères
        # C'est ça qui crée le chevauchement !
        start += chunk_size - overlap

    return chunks


def main():
    """Charge les pages scrapées et les découpe en chunks."""

    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("DÉCOUPAGE DU TEXTE EN CHUNKS")
    print("=" * 50)

    all_chunks = []

    # Lister tous les fichiers .json dans data/raw/
    raw_files = sorted(RAW_DIR.glob("*.json"))

    if not raw_files:
        print("Aucun fichier trouvé dans data/raw/")
        print("Lance d'abord : python 1_scraper.py")
        return

    for filepath in raw_files:
        # Charger le JSON
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        print(f"\nTraitement de : {data['url']}")
        print(f"  Taille du texte : {len(data['content'])} caractères")

        # Découper le contenu en chunks
        chunks = chunk_text(data["content"], CHUNK_SIZE, CHUNK_OVERLAP)
        print(f"  Nombre de chunks : {len(chunks)}")

        # Pour chaque chunk, on crée un objet avec les métadonnées
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "id": f"{filepath.stem}_chunk_{i}",  # ID unique
                "text": chunk,                         # Le texte du chunk
                "metadata": {
                    "source_url": data["url"],         # D'où vient ce texte
                    "page_title": data["title"],       # Titre de la page
                    "chunk_index": i,                  # Numéro du chunk
                    "source_file": filepath.name,      # Fichier source
                },
            })

    # Sauvegarder tous les chunks dans un seul fichier
    output_file = CHUNKS_DIR / "all_chunks.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 50}")
    print(f"Chunking terminé ! {len(all_chunks)} chunks créés.")
    print(f"Sauvegardé dans : {output_file}")
    print(f"{'=' * 50}")

    # Afficher un aperçu des premiers chunks pour vérification
    print("\n--- Aperçu des 3 premiers chunks ---")
    for chunk in all_chunks[:3]:
        print(f"\n[{chunk['id']}]")
        print(f"Source: {chunk['metadata']['source_url']}")
        # Afficher les 150 premiers caractères du chunk
        print(f"Texte: {chunk['text'][:150]}...")


if __name__ == "__main__":
    main()
