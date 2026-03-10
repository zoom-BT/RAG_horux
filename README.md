# RAG Horux ITS

Chatbot intelligent qui repond aux questions sur Horux ITS en se basant sur le contenu du site web [horux-its.com](https://horux-its.com).

## Comment ca marche

```
Question utilisateur
       |
       v
[1. Embedding] Transforme la question en vecteur numerique (Gemini)
       |
       v
[2. Recherche] Trouve les passages les plus similaires (ChromaDB)
       |
       v
[3. Generation] Gemini genere une reponse basee sur ces passages
       |
       v
Reponse + Sources
```

## Stack technique

| Composant | Outil | Cout |
|-----------|-------|------|
| LLM | Google Gemini 2.5 Flash | Gratuit |
| Embeddings | Gemini Embedding 001 | Gratuit |
| Vector Store | ChromaDB | Gratuit (local) |
| Scraping | Playwright | Gratuit |
| Interface web | Streamlit | Gratuit |

## Installation

### Pre-requis
- Python 3.10+
- Une cle API Google Gemini gratuite : https://aistudio.google.com/apikey

### Setup

```bash
# 1. Installer les dependances
py -m pip install -r requirements.txt

# 2. Installer le navigateur pour le scraping
py -m playwright install chromium

# 3. Configurer la cle API
# Editer le fichier .env et remplacer "ta-cle-ici" par ta cle
```

## Utilisation

### Alimenter la base de connaissances

Lancer les scripts dans l'ordre :

```bash
py 1_scraper.py      # Scrape le site horux-its.com
py 2_chunker.py      # Decoupe le texte en morceaux
py 3_embedder.py     # Genere les embeddings et stocke dans ChromaDB
```

### Lancer le chatbot

**Interface web (recommande) :**
```bash
py -m streamlit run 5_app_web.py --server.headless true
# Ouvrir http://localhost:8501
```

**Terminal :**
```bash
py 4_chatbot.py
```

## Structure du projet

```
RAG/
├── .env                 # Cle API Google Gemini
├── config.py            # Configuration centralisee
├── requirements.txt     # Dependances Python
├── 1_scraper.py         # Scraping du site (Playwright)
├── 2_chunker.py         # Decoupage du texte en chunks
├── 3_embedder.py        # Embeddings + stockage ChromaDB
├── 4_chatbot.py         # Chatbot terminal
├── 5_app_web.py         # Interface web Streamlit
├── data/
│   ├── raw/             # Pages scrapees (JSON)
│   └── chunks/          # Texte decoupe
└── chroma_db/           # Base de donnees vectorielle
```

## Configuration

Tous les parametres sont dans `config.py` :

| Parametre | Valeur par defaut | Description |
|-----------|-------------------|-------------|
| `CHUNK_SIZE` | 500 | Taille des morceaux de texte (caracteres) |
| `CHUNK_OVERLAP` | 100 | Chevauchement entre morceaux |
| `TOP_K` | 5 | Nombre de passages recuperes par question |
| `LLM_MODEL` | gemini-2.5-flash | Modele de generation |
| `EMBEDDING_MODEL` | gemini-embedding-001 | Modele d'embedding |

## Mettre a jour les donnees

Si le site Horux change, relancer les 3 scripts :

```bash
py 1_scraper.py && py 2_chunker.py && py 3_embedder.py
```

## Ajouter d'autres sources (scalabilite)

L'architecture est concue pour etre etendue. Il suffit de creer un nouveau script qui produit des fichiers JSON au meme format dans `data/raw/` :

```json
{
  "url": "source_du_document",
  "title": "titre",
  "content": "texte complet",
  "scraped_at": "2024-01-01T00:00:00"
}
```

Puis relancer `2_chunker.py` et `3_embedder.py`.
