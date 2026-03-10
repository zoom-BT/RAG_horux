# Workflow detaille du RAG Horux ITS

Ce document explique en detail comment chaque etape du pipeline fonctionne,
du scraping du site web jusqu'a la reponse du chatbot.

---

## Vue d'ensemble

```
 SITE WEB                TEXTE BRUT              CHUNKS                 VECTEURS               BASE VECTORIELLE
 horux-its.com  ──[1]──> data/raw/*.json ──[2]──> data/chunks/ ──[3]──> embeddings ──[3]──> ChromaDB
                                                                                               |
                                                                                               |
 QUESTION ────────────────────────────────────[4]──> Recherche + Generation ──> REPONSE
```

| Etape | Script | Entree | Sortie |
|-------|--------|--------|--------|
| 1. Scraping | `1_scraper.py` | URLs du site | `data/raw/*.json` |
| 2. Chunking | `2_chunker.py` | Fichiers JSON bruts | `data/chunks/all_chunks.json` |
| 3. Embedding | `3_embedder.py` | Chunks texte | `chroma_db/` (base vectorielle) |
| 4. RAG | `4_chatbot.py` / `5_app_web.py` | Question utilisateur | Reponse + sources |

---

## Etape 1 : Scraping (`1_scraper.py`)

### Objectif
Recuperer le contenu textuel de chaque page du site horux-its.com.

### Probleme
Le site Horux est une **SPA (Single Page Application)**. Le HTML initial est
quasiment vide — c'est le JavaScript qui injecte le contenu apres le chargement.
Un simple `requests.get()` ne recupere que le squelette vide.

### Solution
Utiliser **Playwright**, qui ouvre un vrai navigateur Chromium en arriere-plan
(mode "headless"). Le navigateur execute le JavaScript comme le ferait un
utilisateur, puis on recupere le texte visible.

### Flux detaille

```
                    Playwright lance Chromium (invisible)
                                |
                                v
        Pour chaque URL dans config.URLS_TO_SCRAPE :
                                |
                                v
                page.goto(url, wait_until="domcontentloaded")
                     (charge la page HTML de base)
                                |
                                v
                page.wait_for_timeout(5000ms)
                     (attend que le JS injecte le contenu)
                                |
                                v
                page.inner_text("body")
                     (extrait TOUT le texte visible)
                                |
                                v
                Nettoyage : supprime les lignes vides
                                |
                                v
                Sauvegarde en JSON dans data/raw/
```

### Format de sortie

Chaque page produit un fichier JSON :

```json
{
  "url": "https://horux-its.com/thot",
  "title": "Horux - THOT",
  "content": "THOT\nL'hyperviseur de mobilite\nTHOT observe, comprend et agit...",
  "scraped_at": "2026-02-17T19:45:00.123456"
}
```

### Pages scrapees (7 au total)

| Page | Fichier | Taille |
|------|---------|--------|
| Accueil | `accueil.json` | ~3 600 car. |
| Produits | `product.json` | ~5 700 car. |
| Services | `services.json` | ~5 700 car. |
| THOT | `thot.json` | ~4 200 car. |
| Equipements ITS | `equipementITS.json` | ~2 900 car. |
| Contact | `contact.json` | ~900 car. |
| Blog | `blog.json` | ~1 200 car. |

### Pourquoi `domcontentloaded` et pas `networkidle` ?
`networkidle` attend que le reseau soit completement calme (plus aucune requete).
Les SPA font souvent des requetes continues (analytics, websockets, etc.),
ce qui fait que `networkidle` ne se resout jamais → timeout.
`domcontentloaded` + un delai fixe de 5s est plus fiable.

---

## Etape 2 : Chunking (`2_chunker.py`)

### Objectif
Decouper le texte brut en morceaux (chunks) de taille optimale pour l'embedding.

### Pourquoi decouper ?

Les modeles d'embedding transforment un texte en UN SEUL vecteur.
Si le texte est trop long, le vecteur represente une "moyenne" de tous les sujets
abordes → il devient vague et peu utile pour la recherche.

```
  MAUVAIS : Embedding d'une page entiere (5000 car.)
  ┌─────────────────────────────────────────────────────┐
  │ Parle de THOT, des capteurs, de l'equipe, du prix  │
  │ Vecteur = moyenne de tout → imprécis                │
  └─────────────────────────────────────────────────────┘

  BON : Embedding d'un chunk (500 car.)
  ┌──────────────────────────┐
  │ Parle uniquement de THOT │
  │ Vecteur = cible → precis │
  └──────────────────────────┘
```

### Le chevauchement (overlap)

On decoupe avec un chevauchement de 100 caracteres pour ne pas couper
une idee en plein milieu :

```
Texte original (1200 caracteres) :
|============================================================|

Sans overlap (chunks de 500) :
|=====CHUNK 1=====|=====CHUNK 2=====|====CHUNK 3====|
                  ^                  ^
            coupure nette      coupure nette
            (phrase coupee!)   (phrase coupee!)

Avec overlap de 100 (chunks de 500, avance de 400) :
|=====CHUNK 1=====|
             |=====CHUNK 2=====|
                          |=====CHUNK 3=====|
             ^^^^         ^^^^
          overlap       overlap
     (les phrases sont completes dans au moins 1 chunk)
```

### Flux detaille

```
    Charge chaque fichier data/raw/*.json
                    |
                    v
    Extrait le champ "content"
                    |
                    v
    Boucle : start = 0
        chunk = texte[start : start+500]
        start += 400  (= 500 - 100 d'overlap)
                    |
                    v
    Chaque chunk recoit un ID unique et ses metadonnees :
        id: "thot_chunk_3"
        metadata: { source_url, page_title, chunk_index }
                    |
                    v
    Tout est sauvegarde dans data/chunks/all_chunks.json
```

### Format de sortie

```json
[
  {
    "id": "thot_chunk_0",
    "text": "THOT\nL'hyperviseur de mobilite\nTHOT observe...",
    "metadata": {
      "source_url": "https://horux-its.com/thot",
      "page_title": "Horux - THOT",
      "chunk_index": 0,
      "source_file": "thot.json"
    }
  },
  {
    "id": "thot_chunk_1",
    "text": "...comprend et agit. Il centralise les donnees...",
    "metadata": { ... }
  }
]
```

### Statistiques
- 7 pages scrapees → **65 chunks** generes
- Taille moyenne d'un chunk : ~370 caracteres

---

## Etape 3 : Embedding + Stockage (`3_embedder.py`)

### Objectif
Transformer chaque chunk de texte en un vecteur numerique et le stocker
dans ChromaDB pour pouvoir faire des recherches par similarite.

### C'est quoi un embedding ?

Un embedding transforme du texte en une **liste de nombres** (un vecteur).
Le modele Gemini Embedding produit des vecteurs de 768 dimensions.

```
"THOT supervise le trafic"  →  [0.023, -0.156, 0.891, 0.034, ..., 0.445]
                                         768 nombres
```

### La propriete magique

Des textes qui parlent du meme sujet produisent des vecteurs **proches** :

```
    Espace vectoriel (simplifie en 2D) :

    ^
    |     ● "THOT centralise la mobilite"
    |    ●  "hyperviseur de trafic"
    |   ●   "supervision en temps reel"
    |
    |                          ● "tarif abonnement mensuel"
    |                         ●  "prix des licences"
    |
    +──────────────────────────────────────>

    Les 3 premiers sont proches → meme sujet (supervision)
    Les 2 derniers sont proches → meme sujet (prix)
    Les 2 groupes sont eloignes → sujets differents
```

### C'est quoi ChromaDB ?

ChromaDB est une **base de donnees vectorielle**. Elle stocke :
- Le vecteur (embedding)
- Le texte original (document)
- Les metadonnees (URL source, etc.)

Et elle sait repondre a : "Donne-moi les N vecteurs les plus proches de X"
en utilisant la **distance cosinus** (mesure de similarite entre vecteurs).

### Flux detaille

```
    Charge data/chunks/all_chunks.json (65 chunks)
                    |
                    v
    Initialise le client Gemini (avec la cle API du .env)
                    |
                    v
    Initialise ChromaDB (dossier chroma_db/)
    Cree la collection "horux_website"
                    |
                    v
    Traite les chunks par lots de 20 :
        |
        |→ Envoie 20 textes a l'API Gemini Embedding
        |→ Recoit 20 vecteurs de 768 dimensions
        |→ Stocke dans ChromaDB :
        |     collection.add(
        |       ids = ["thot_chunk_0", "thot_chunk_1", ...],
        |       embeddings = [[0.023, ...], [0.045, ...], ...],
        |       documents = ["THOT observe...", "comprend et agit...", ...],
        |       metadatas = [{url: "...", title: "..."}, ...]
        |     )
        |→ Pause de 1s (respect du quota API gratuit)
        |
        v
    Repete pour les 4 lots (65 chunks / 20 par lot)
```

### Pourquoi par lots de 20 ?

- L'API Gemini gratuite a un **quota** (15 requetes/minute)
- Envoyer 20 textes en une seule requete est plus efficace que 20 requetes separees
- La pause de 1s entre les lots evite de depasser le quota

### Ce qui est stocke sur disque

```
chroma_db/
├── chroma.sqlite3       ← Metadonnees + index
└── [dossiers internes]  ← Vecteurs compresses
```

ChromaDB utilise SQLite + des fichiers binaires pour stocker les vecteurs.
Au prochain lancement, il recharge tout depuis le disque (pas besoin de
recalculer les embeddings).

---

## Etape 4 : RAG — Recherche + Generation (`4_chatbot.py` / `5_app_web.py`)

### Objectif
Quand l'utilisateur pose une question, trouver les passages pertinents
et generer une reponse basee sur ces passages.

### Les 3 etapes du RAG

**R** = Retrieval (Recuperation)
**A** = Augmented (Enrichissement)
**G** = Generation

### Flux detaille

```
Utilisateur : "C'est quoi THOT ?"
                    |
                    v
    ┌─────────────────────────────────────┐
    │  [R] RETRIEVAL                      │
    │                                     │
    │  1. Embedding de la question :      │
    │     "C'est quoi THOT ?"             │
    │          → [0.019, -0.145, ...]     │
    │                                     │
    │  2. Recherche dans ChromaDB :       │
    │     collection.query(               │
    │       query_embeddings=[...],       │
    │       n_results=5                   │
    │     )                               │
    │                                     │
    │  3. ChromaDB retourne les 5 chunks  │
    │     dont les vecteurs sont les      │
    │     plus proches de la question :   │
    │                                     │
    │     - thot_chunk_0 (sim: 47%)       │
    │     - thot_chunk_1 (sim: 42%)       │
    │     - thot_chunk_2 (sim: 38%)       │
    │     - product_chunk_5 (sim: 31%)    │
    │     - accueil_chunk_3 (sim: 28%)    │
    └─────────────────────────────────────┘
                    |
                    v
    ┌─────────────────────────────────────┐
    │  [A] AUGMENTED                      │
    │                                     │
    │  Construction du prompt :           │
    │                                     │
    │  "Tu es un assistant Horux ITS.     │
    │   Reponds en te basant UNIQUEMENT   │
    │   sur le contexte ci-dessous.       │
    │                                     │
    │   === CONTEXTE ===                  │
    │   [chunk 1] THOT observe, comprend  │
    │   et agit...                        │
    │   ---                               │
    │   [chunk 2] L'hyperviseur           │
    │   centralise les donnees...         │
    │   ---                               │
    │   [chunk 3] ...                     │
    │   === FIN CONTEXTE ===              │
    │                                     │
    │   Question : C'est quoi THOT ?"     │
    └─────────────────────────────────────┘
                    |
                    v
    ┌─────────────────────────────────────┐
    │  [G] GENERATION                     │
    │                                     │
    │  Envoi du prompt a Gemini 2.5 Flash │
    │                                     │
    │  Gemini lit le contexte et genere   │
    │  une reponse FIDELE aux documents : │
    │                                     │
    │  "THOT est un hyperviseur de        │
    │   mobilite qui centralise, analyse  │
    │   et pilote en temps reel           │
    │   l'ensemble des flux de mobilite   │
    │   d'un territoire..."               │
    └─────────────────────────────────────┘
                    |
                    v
    Reponse affichee + Sources (URLs des pages utilisees)
```

### Pourquoi le RAG et pas juste un LLM ?

| Sans RAG | Avec RAG |
|----------|----------|
| Le LLM ne connait pas Horux | Le LLM recoit les vrais documents |
| Il invente des reponses (hallucinations) | Il repond a partir de faits |
| Reponses generiques | Reponses precises et sourcees |
| Pas de sources citees | Sources affichees |

### La similarite cosinus

ChromaDB mesure la "proximite" entre deux vecteurs avec la **distance cosinus**.
C'est comme mesurer l'angle entre deux fleches :

```
    Angle petit = tres similaires (cosinus proche de 1)

         /  question
        /
       / ) petit angle
      /______ chunk pertinent


    Angle grand = peu similaires (cosinus proche de 0)

      |  question
      |
      |
      |
      ____________ chunk non pertinent
```

Le score de similarite affiche (ex: 47%) = 1 - distance.
Plus c'est eleve, plus le chunk est pertinent.

---

## Resume : Cycle de vie d'une donnee

```
Page web "THOT"
    |
    | [1_scraper.py]
    v
"THOT observe, comprend et agit. Il transforme la donnee en
intelligence actionnable grace a trois piliers : centralisation,
analyse et prevision des flux de mobilite."
    |
    | [2_chunker.py]
    v
Chunk: "THOT observe, comprend et agit. Il transforme la donnee
en intelligence actionnable grace a trois piliers..."
    |
    | [3_embedder.py]
    v
Embedding: [0.023, -0.156, 0.891, 0.034, ..., 0.445]
    |
    | Stocke dans ChromaDB
    v
┌──────────────────────────────────┐
│ ChromaDB                         │
│  id: thot_chunk_0                │
│  vector: [0.023, -0.156, ...]    │
│  text: "THOT observe..."         │
│  meta: {url: ".../thot"}         │
└──────────────────────────────────┘
    |
    | Question: "C'est quoi THOT ?"
    | → embedding question → recherche similarite
    v
Top 5 chunks retrouves → injectes dans le prompt → Gemini repond
```
