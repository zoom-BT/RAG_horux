"""
=== ÉTAPE 5 : INTERFACE WEB AVEC STREAMLIT ===

C'EST QUOI STREAMLIT ?
→ C'est une bibliothèque Python qui permet de créer des interfaces web
  en quelques lignes, sans connaître HTML/CSS/JavaScript.
  Parfait pour des prototypes et des outils internes.

COMMENT LANCER :
    streamlit run 5_app_web.py

  Ça ouvre automatiquement ton navigateur sur http://localhost:8501

L'APP A 2 PAGES :
- Chat : le chatbot RAG interactif
- Evaluation : les graphiques de performance du RAG
"""

import os
import json
from pathlib import Path
import streamlit as st
from google import genai
from dotenv import load_dotenv
import chromadb
from config import (
    BASE_DIR,
    CHROMA_DIR,
    EMBEDDING_MODEL,
    LLM_MODEL,
    COLLECTION_NAME,
    TOP_K,
)

load_dotenv()


# === FONCTIONS UTILITAIRES ===

def search_similar_chunks(collection, gemini_client, query, top_k):
    """Cherche les chunks les plus similaires à la question."""
    result = gemini_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=[query],
    )
    query_embedding = result.embeddings[0].values
    return collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )


def build_prompt(query, context_chunks):
    """Construit le prompt enrichi avec le contexte."""
    context = "\n\n---\n\n".join(context_chunks)
    return f"""Tu es un assistant virtuel pour Horux ITS, une entreprise spécialisée dans les solutions de mobilité urbaine intelligente.

Réponds à la question de l'utilisateur en te basant UNIQUEMENT sur le contexte fourni ci-dessous.
Si le contexte ne contient pas assez d'informations pour répondre, dis-le honnêtement.
Réponds en français, de manière claire et professionnelle.

=== CONTEXTE (extrait du site horux-its.com) ===
{context}
=== FIN DU CONTEXTE ===

Question : {query}

Réponse :"""


# === CHARGEMENT DES RESSOURCES ===

@st.cache_resource
def load_chroma():
    """Charge la base vectorielle ChromaDB."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(name=COLLECTION_NAME)


def load_gemini(api_key: str = None):
    """
    Cree le client Gemini.
    Si une cle API est fournie, on l'utilise.
    Sinon on prend celle du .env
    """
    if api_key:
        return genai.Client(api_key=api_key)
    return genai.Client()


# === CONFIGURATION DE LA PAGE ===

st.set_page_config(
    page_title="Horux ITS - Assistant RAG",
    page_icon="🚦",
    layout="wide",
)

# === SIDEBAR (cle API + infos) ===

with st.sidebar:
    st.header("Configuration")

    # Champ pour la cle API
    # type="password" masque la cle avec des points
    # La valeur par defaut vient du .env
    default_key = os.environ.get("GOOGLE_API_KEY", "")
    api_key_input = st.text_input(
        "Cle API Google Gemini",
        value=default_key,
        type="password",
        help="Va sur https://aistudio.google.com/apikey pour obtenir une cle gratuite",
    )

    # Bouton pour sauvegarder la cle dans le .env
    if st.button("Sauvegarder dans .env"):
        env_path = BASE_DIR / ".env"
        with open(env_path, "w", encoding="utf-8") as f:
            f.write("# ===========================================\n")
            f.write("# CONFIGURATION API\n")
            f.write("# ===========================================\n")
            f.write(f"GOOGLE_API_KEY={api_key_input}\n")
        st.success("Cle sauvegardee !")
        # Mettre a jour la variable d'environnement
        os.environ["GOOGLE_API_KEY"] = api_key_input
        # Vider le cache pour recharger le client Gemini
        st.cache_resource.clear()
        st.rerun()

    st.divider()

# === INITIALISATION ===

try:
    collection = load_chroma()
    gemini_client = load_gemini(api_key_input if api_key_input else None)
except Exception as e:
    st.error(f"Erreur de chargement : {e}")
    st.info("Lance d'abord les scripts 1, 2, 3 pour alimenter la base.")
    st.stop()


# === NAVIGATION PAR ONGLETS ===
# st.tabs cree des onglets en haut de la page
# Chaque onglet a son propre contenu

tab_chat, tab_eval = st.tabs(["💬 Chat", "📊 Evaluation"])


# ============================================================
# ONGLET 1 : CHAT
# ============================================================

with tab_chat:
    st.title("🚦 Assistant Horux ITS")
    st.caption("Posez vos questions sur les solutions de mobilite urbaine Horux")

    # Historique du chat
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message:
                with st.expander("Sources"):
                    for src in message["sources"]:
                        st.markdown(f"- [{src['url']}]({src['url']}) — similarite : {src['score']}")

    # Barre de saisie
    if prompt := st.chat_input("Posez votre question sur Horux ITS..."):
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            with st.spinner("Recherche en cours..."):
                results = search_similar_chunks(collection, gemini_client, prompt, TOP_K)
                chunks = results["documents"][0]
                metadatas = results["metadatas"][0]
                distances = results["distances"][0]

            with st.spinner("Generation de la reponse..."):
                full_prompt = build_prompt(prompt, chunks)
                response = gemini_client.models.generate_content(
                    model=LLM_MODEL,
                    contents=full_prompt,
                )

            st.markdown(response.text)

            sources = []
            seen_urls = set()
            for meta, dist in zip(metadatas, distances):
                url = meta["source_url"]
                if url not in seen_urls:
                    seen_urls.add(url)
                    sources.append({"url": url, "score": f"{1 - dist:.0%}"})

            with st.expander("Sources"):
                for src in sources:
                    st.markdown(f"- [{src['url']}]({src['url']}) — similarite : {src['score']}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": response.text,
            "sources": sources,
        })


# ============================================================
# ONGLET 2 : EVALUATION
# ============================================================

with tab_eval:
    st.title("📊 Evaluation du RAG")
    st.caption("Resultats de l'evaluation automatique par LLM-as-a-Judge")

    # Charger les resultats d'evaluation
    eval_file = BASE_DIR / "data" / "evaluation_results.json"

    if not eval_file.exists():
        st.warning("Aucun resultat d'evaluation trouve.")
        st.info("Lance d'abord : `py 6_evaluation.py`")
        st.stop()

    with open(eval_file, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    summary = eval_data["summary"]
    detailed = eval_data["detailed_results"]

    # --- Noms lisibles pour les metriques ---
    METRIC_NAMES = {
        "faithfulness": "Fidelite",
        "answer_relevancy": "Pertinence Reponse",
        "context_relevancy": "Pertinence Contexte",
        "correctness": "Justesse",
    }

    METRIC_DESCRIPTIONS = {
        "faithfulness": "La reponse est-elle fidele au contexte ? (detecte les hallucinations)",
        "answer_relevancy": "La reponse repond-elle bien a la question posee ?",
        "context_relevancy": "Les chunks recuperes sont-ils pertinents pour la question ?",
        "correctness": "La reponse correspond-elle a la reponse attendue ?",
    }

    # ======================
    # SECTION 1 : Score global
    # ======================
    st.header("Score global")

    means = {}
    for metric, data in summary.items():
        if data["scores"]:
            means[metric] = data["mean"]

    if means:
        global_avg = sum(means.values()) / len(means)

        # Grande metrique au centre
        col_global, col_interpretation = st.columns([1, 2])

        with col_global:
            st.metric(
                label="Score Global",
                value=f"{global_avg:.1f} / 5",
                delta=f"{'Excellent' if global_avg >= 4.5 else 'Bon' if global_avg >= 3.5 else 'Moyen' if global_avg >= 2.5 else 'Faible'}",
            )

        with col_interpretation:
            if global_avg >= 4.5:
                st.success("EXCELLENT — Le RAG fonctionne tres bien !")
            elif global_avg >= 3.5:
                st.success("BON — Le RAG fonctionne bien, quelques ameliorations possibles.")
            elif global_avg >= 2.5:
                st.warning("MOYEN — Le RAG a besoin d'ameliorations.")
            else:
                st.error("FAIBLE — Le RAG necessite des corrections importantes.")

            st.caption(f"Base sur {len(detailed)} questions evaluees | Modele : {LLM_MODEL}")

    st.divider()

    # ======================
    # SECTION 2 : Les 4 metriques
    # ======================
    st.header("Detail par metrique")

    # 4 colonnes, une par metrique
    cols = st.columns(4)

    for i, (metric, data) in enumerate(summary.items()):
        with cols[i]:
            name = METRIC_NAMES.get(metric, metric)
            desc = METRIC_DESCRIPTIONS.get(metric, "")
            scores = data["scores"]
            mean = data["mean"] if scores else 0

            # Couleur selon le score
            if mean >= 4:
                st.markdown(f"### 🟢 {name}")
            elif mean >= 3:
                st.markdown(f"### 🟡 {name}")
            else:
                st.markdown(f"### 🔴 {name}")

            st.metric(label="Score moyen", value=f"{mean:.1f} / 5")
            st.caption(desc)

            # Mini barre de progression (0 a 1)
            st.progress(mean / 5)

            # Scores individuels
            if scores:
                st.markdown("**Scores par question :**")
                for j, s in enumerate(scores):
                    bar = "⬛" * s + "⬜" * (5 - s)
                    st.text(f"  Q{j+1}: {bar} {s}/5")

    st.divider()

    # ======================
    # SECTION 3 : Graphique radar
    # ======================
    st.header("Vue radar")

    if means:
        import pandas as pd

        # Preparer les donnees pour un bar chart horizontal
        chart_data = pd.DataFrame({
            "Metrique": [METRIC_NAMES.get(m, m) for m in means.keys()],
            "Score": list(means.values()),
        })

        st.bar_chart(chart_data, x="Metrique", y="Score", horizontal=True)

    st.divider()

    # ======================
    # SECTION 4 : Detail par question
    # ======================
    st.header("Detail par question")

    for i, result in enumerate(detailed):
        question = result["question"]
        answer = result["answer"]
        expected = result["expected"]
        scores = result["scores"]

        # Score moyen de cette question
        q_scores = [v["score"] for v in scores.values()]
        q_avg = sum(q_scores) / len(q_scores) if q_scores else 0

        # Couleur de l'icone selon le score
        icon = "🟢" if q_avg >= 4 else "🟡" if q_avg >= 3 else "🔴"

        with st.expander(f"{icon} Q{i+1} : {question}  —  {q_avg:.1f}/5"):
            # Reponse generee vs attendue
            col_gen, col_exp = st.columns(2)

            with col_gen:
                st.markdown("**Reponse du RAG :**")
                st.info(answer)

            with col_exp:
                st.markdown("**Reponse attendue :**")
                st.success(expected)

            # Scores de cette question
            st.markdown("**Scores :**")
            score_cols = st.columns(4)
            for j, (metric, score_data) in enumerate(scores.items()):
                with score_cols[j]:
                    name = METRIC_NAMES.get(metric, metric)
                    s = score_data["score"]
                    st.metric(label=name, value=f"{s}/5")
                    st.progress(s / 5)

            # Raisons du LLM-juge
            st.markdown("**Explications du LLM-juge :**")
            for metric, score_data in scores.items():
                name = METRIC_NAMES.get(metric, metric)
                reason = score_data.get("reason", "")
                if reason:
                    st.markdown(f"- **{name}** : {reason}")

    st.divider()

    # ======================
    # SECTION 5 : Pistes d'amelioration
    # ======================
    st.header("Pistes d'amelioration")

    tips = {
        "faithfulness": {
            "problem": "Le LLM hallucine (invente des informations)",
            "solutions": [
                "Renforcer le prompt systeme : 'Base-toi UNIQUEMENT sur le contexte'",
                "Reduire la temperature du LLM (reponses plus factuelles)",
                "Ajouter des instructions de verification dans le prompt",
            ],
        },
        "answer_relevancy": {
            "problem": "Les reponses sont hors sujet",
            "solutions": [
                "Ameliorer le prompt systeme pour mieux cadrer les reponses",
                "Ajouter des exemples de bonnes reponses dans le prompt",
            ],
        },
        "context_relevancy": {
            "problem": "La recherche ne trouve pas les bons chunks",
            "solutions": [
                "Augmenter TOP_K dans config.py (recuperer plus de chunks)",
                "Reduire CHUNK_SIZE (chunks plus cibles)",
                "Ameliorer le scraping (recuperer plus de contenu du site)",
                "Essayer un meilleur modele d'embedding",
            ],
        },
        "correctness": {
            "problem": "Les reponses ne correspondent pas aux attendus",
            "solutions": [
                "Verifier que le contenu scrape contient bien les informations",
                "Ameliorer le chunking pour ne pas couper les infos importantes",
                "Augmenter TOP_K pour donner plus de contexte au LLM",
            ],
        },
    }

    any_low = False
    for metric, data in summary.items():
        if data["scores"] and data["mean"] < 3.5:
            any_low = True
            tip = tips.get(metric, {})
            name = METRIC_NAMES.get(metric, metric)

            st.warning(f"**{name}** ({data['mean']:.1f}/5) — {tip.get('problem', '')}")
            for solution in tip.get("solutions", []):
                st.markdown(f"  - {solution}")

    if not any_low:
        st.success("Toutes les metriques sont au-dessus de 3.5/5. Bon travail !")

    # ======================
    # SIDEBAR (complement)
    # ======================
    with st.sidebar:
        st.header("Infos")
        st.metric("Chunks en base", collection.count())
        st.metric("Questions evaluees", len(detailed))
        if means:
            st.metric("Score global", f"{global_avg:.1f}/5")
        st.divider()
        st.markdown(f"*Modele LLM : {LLM_MODEL}*")
        st.markdown(f"*Embedding : {EMBEDDING_MODEL}*")
        st.divider()
        st.markdown("**Relancer l'evaluation :**")
        st.code("py 6_evaluation.py", language="bash")
