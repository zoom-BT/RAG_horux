"""
=== ETAPE 6 : EVALUATION DU RAG (avec MLflow) ===

POURQUOI EVALUER ?
→ Un RAG peut avoir l'air de "fonctionner" mais donner des reponses
  imprecises, hors sujet ou inventees. L'evaluation mesure objectivement
  la qualite du systeme avec des metriques chiffrees.

COMMENT ON EVALUE ?
→ On utilise la methode "LLM-as-a-Judge" (LLM comme juge).
  On demande a Gemini lui-meme d'evaluer la qualite des reponses.
  C'est une technique standard en IA, utilisee par les chercheurs.

NOUVEAU : MLFLOW TRACKING
→ Chaque run d'evaluation est enregistre dans MLflow.
  On peut ensuite comparer les resultats entre differentes configurations
  (ex: CHUNK_SIZE=300 vs 500, TOP_K=3 vs 5, etc.)

  Pour voir les resultats dans l'interface MLflow :
      mlflow ui --backend-store-uri file:///F:/Desktop/GI_manager/HORUX/RAG/mlruns
  Puis ouvrir http://localhost:5000 dans le navigateur.

LES 4 METRIQUES :

  1. FIDELITE (Faithfulness)
     La reponse est-elle fidele au contexte fourni ?
     Detecte les hallucinations (infos inventees).
     → "La reponse dit-elle UNIQUEMENT des choses presentes dans les chunks ?"

  2. PERTINENCE DE LA REPONSE (Answer Relevancy)
     La reponse repond-elle bien a la question posee ?
     → "Si on pose 'Qu'est-ce que THOT ?', la reponse parle-t-elle de THOT ?"

  3. PERTINENCE DU CONTEXTE (Context Relevancy)
     Les chunks recuperes sont-ils pertinents pour la question ?
     Evalue la qualite de la RECHERCHE (le "R" du RAG).
     → "Les chunks trouves parlent-ils du bon sujet ?"

  4. JUSTESSE (Correctness)
     La reponse correspond-elle a la reponse attendue ?
     Compare avec une reponse de reference preparee a l'avance.
     → "La reponse du RAG dit-elle la meme chose que la reponse attendue ?"

SCHEMA :

  Question + Reponse attendue (notre jeu de test)
            |
            v
  Le RAG genere sa reponse + recupere les chunks
            |
            v
  Le LLM-juge note chaque metrique de 1 a 5
            |
            v
  MLflow enregistre parametres + scores + artefacts
            |
            v
  Rapport final avec scores moyens

COMMENT LANCER :
    py 6_evaluation.py

VOIR LES RESULTATS MLFLOW :
    mlflow ui --backend-store-uri file:///F:/Desktop/GI_manager/HORUX/RAG/mlruns
"""

import sys
import io
import json
import time
from datetime import datetime
from google import genai
from dotenv import load_dotenv
import chromadb
import mlflow
from config import (
    CHROMA_DIR,
    EMBEDDING_MODEL,
    LLM_MODEL,
    COLLECTION_NAME,
    TOP_K,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_DIR,
    BASE_DIR,
)

# Forcer la sortie en UTF-8 sur Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

load_dotenv()

# =====================================================
# CONFIGURATION MLFLOW
# =====================================================
# On dit a MLflow de stocker les donnees en LOCAL (pas de serveur distant)
# C'est un simple dossier "mlruns/" dans le projet
mlflow.set_tracking_uri(f"file:///{str(MLFLOW_TRACKING_DIR).replace(chr(92), '/')}")
# On cree (ou recupere) l'experience "horux_rag_evaluation"
# Une "experience" = un groupe de runs. Chaque run = une execution d'evaluation
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)


# =====================================================
# JEU DE TEST
# =====================================================
# Chaque entree contient :
#   - question : ce qu'on demande au RAG
#   - expected : la reponse attendue (reference)
#
# C'est TOI qui ecris ces questions/reponses a partir
# de ta connaissance du site. Plus tu en mets, plus
# l'evaluation est fiable.
# =====================================================

TEST_SET = [
    {
        "question": "Qu'est-ce que THOT ?",
        "expected": "THOT est un hyperviseur de mobilite developpe par Horux. Il centralise, analyse et pilote en temps reel les flux de mobilite d'un territoire.",
    },
    {
        "question": "Quels sont les produits proposes par Horux ?",
        "expected": "Horux propose des solutions de supervision du trafic en temps reel, de comptage de trafic, un hyperviseur de mobilite (THOT), et des equipements ITS innovants.",
    },
    {
        "question": "Ou se trouve Horux ?",
        "expected": "Horux est basee a Paris, France, au 59 Rue de Ponthieu, 75008.",
    },
    {
        "question": "Quels services propose Horux ?",
        "expected": "Horux propose des services de supervision du trafic, comptage de trafic, hyperviseurs de mobilite et des equipements ITS pour les villes intelligentes.",
    },
    {
        "question": "Comment contacter Horux ?",
        "expected": "On peut contacter Horux par telephone ou par email via la page contact du site horux-its.com.",
    },
    {
        "question": "Quels types d'equipements ITS sont proposes ?",
        "expected": "Horux propose des equipements de transport intelligents (ITS) pour la supervision et le comptage du trafic urbain.",
    },
    {
        "question": "En quelle annee Horux a ete fondee ?",
        "expected": "Horux a ete fondee en 2020.",
    },
    {
        "question": "Quels sont les piliers de THOT ?",
        "expected": "THOT repose sur trois piliers : la centralisation des donnees de mobilite, l'analyse des donnees brutes en indicateurs exploitables, et la prevision des flux.",
    },
]


# =====================================================
# FONCTIONS DU RAG (reprises du chatbot)
# =====================================================

def search_similar_chunks(collection, gemini_client, query, top_k):
    """Cherche les chunks les plus similaires a la question."""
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
    """Construit le prompt RAG."""
    context = "\n\n---\n\n".join(context_chunks)
    return f"""Tu es un assistant virtuel pour Horux ITS, une entreprise specialisee dans les solutions de mobilite urbaine intelligente.

Reponds a la question de l'utilisateur en te basant UNIQUEMENT sur le contexte fourni ci-dessous.
Si le contexte ne contient pas assez d'informations pour repondre, dis-le honnetement.
Reponds en francais, de maniere claire et professionnelle.

=== CONTEXTE (extrait du site horux-its.com) ===
{context}
=== FIN DU CONTEXTE ===

Question : {query}

Reponse :"""


def generate_rag_answer(collection, gemini_client, question):
    """Execute le pipeline RAG complet et retourne la reponse + contexte."""
    results = search_similar_chunks(collection, gemini_client, question, TOP_K)
    chunks = results["documents"][0]
    distances = results["distances"][0]

    prompt = build_prompt(question, chunks)
    response = gemini_client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
    )

    return {
        "answer": response.text,
        "chunks": chunks,
        "distances": distances,
    }


# =====================================================
# FONCTIONS D'EVALUATION (LLM-as-a-Judge)
# =====================================================

def evaluate_metric(gemini_client, metric_prompt):
    """
    Envoie un prompt d'evaluation au LLM et recupere un score de 1 a 5.

    Le LLM repond avec un JSON : {"score": X, "reason": "..."}
    """
    response = gemini_client.models.generate_content(
        model=LLM_MODEL,
        contents=metric_prompt,
    )

    text = response.text.strip()

    # Extraire le JSON de la reponse
    # Le LLM peut entourer le JSON de ```json ... ```
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[1].split("```")[0].strip()

    try:
        result = json.loads(text)
        return result
    except json.JSONDecodeError:
        # Si le LLM ne retourne pas du JSON valide, on essaie d'extraire le score
        for i in range(5, 0, -1):
            if str(i) in text:
                return {"score": i, "reason": text}
        return {"score": 0, "reason": f"Impossible de parser la reponse : {text[:200]}"}


def eval_faithfulness(gemini_client, question, answer, chunks):
    """
    FIDELITE : La reponse est-elle fidele au contexte ?
    Detecte si le RAG invente des informations (hallucinations).
    """
    context = "\n---\n".join(chunks)
    prompt = f"""Tu es un evaluateur objectif. Evalue la FIDELITE de la reponse par rapport au contexte fourni.

La reponse doit UNIQUEMENT contenir des informations presentes dans le contexte.
Si la reponse ajoute des informations qui ne sont PAS dans le contexte, c'est une hallucination → score bas.

Contexte :
{context}

Question : {question}
Reponse a evaluer : {answer}

Donne un score de 1 a 5 :
  1 = Beaucoup d'hallucinations, infos inventees
  2 = Quelques infos qui ne sont pas dans le contexte
  3 = Globalement fidele mais avec des imprecisions
  4 = Fidele au contexte avec de legeres reformulations
  5 = Parfaitement fidele, tout vient du contexte

Reponds UNIQUEMENT avec ce format JSON :
{{"score": <1-5>, "reason": "<explication courte>"}}"""

    return evaluate_metric(gemini_client, prompt)


def eval_answer_relevancy(gemini_client, question, answer):
    """
    PERTINENCE DE LA REPONSE : La reponse repond-elle a la question ?
    """
    prompt = f"""Tu es un evaluateur objectif. Evalue si la reponse repond bien a la question posee.

Question : {question}
Reponse a evaluer : {answer}

Donne un score de 1 a 5 :
  1 = Completement hors sujet, ne repond pas du tout
  2 = Partiellement hors sujet, repond vaguement
  3 = Repond a la question mais de maniere incomplete
  4 = Bonne reponse, couvre l'essentiel
  5 = Reponse parfaite, complete et directe

Reponds UNIQUEMENT avec ce format JSON :
{{"score": <1-5>, "reason": "<explication courte>"}}"""

    return evaluate_metric(gemini_client, prompt)


def eval_context_relevancy(gemini_client, question, chunks):
    """
    PERTINENCE DU CONTEXTE : Les chunks recuperes sont-ils pertinents ?
    Evalue la qualite de la recherche vectorielle.
    """
    context = "\n---\n".join(chunks)
    prompt = f"""Tu es un evaluateur objectif. Evalue si les passages recuperes sont pertinents pour repondre a la question.

Question : {question}

Passages recuperes :
{context}

Donne un score de 1 a 5 :
  1 = Aucun passage n'est pertinent
  2 = Un seul passage est vaguement pertinent
  3 = Quelques passages sont pertinents
  4 = La plupart des passages sont pertinents
  5 = Tous les passages sont tres pertinents pour la question

Reponds UNIQUEMENT avec ce format JSON :
{{"score": <1-5>, "reason": "<explication courte>"}}"""

    return evaluate_metric(gemini_client, prompt)


def eval_correctness(gemini_client, question, answer, expected):
    """
    JUSTESSE : La reponse correspond-elle a la reponse attendue ?
    """
    prompt = f"""Tu es un evaluateur objectif. Compare la reponse generee avec la reponse attendue.

Question : {question}
Reponse attendue (reference) : {expected}
Reponse generee (a evaluer) : {answer}

Donne un score de 1 a 5 :
  1 = Completement differente ou incorrecte
  2 = Quelques elements corrects mais beaucoup d'erreurs
  3 = Partiellement correcte, des elements manquent
  4 = Correcte dans l'ensemble, details mineurs manquants
  5 = Parfaitement alignee avec la reponse attendue

Reponds UNIQUEMENT avec ce format JSON :
{{"score": <1-5>, "reason": "<explication courte>"}}"""

    return evaluate_metric(gemini_client, prompt)


# =====================================================
# FONCTION PRINCIPALE
# =====================================================

def main():
    print("=" * 60)
    print("EVALUATION DU RAG - HORUX ITS (avec MLflow)")
    print("=" * 60)

    # --- Initialiser ---
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        collection = chroma_client.get_collection(name=COLLECTION_NAME)
    except Exception:
        print("Base de donnees vide ! Lance d'abord les scripts 1, 2, 3.")
        return

    gemini_client = genai.Client()
    n_chunks = collection.count()
    print(f"Base chargee : {n_chunks} chunks")
    print(f"Questions de test : {len(TEST_SET)}")
    print(f"Modele LLM : {LLM_MODEL}")
    print(f"Modele Embedding : {EMBEDDING_MODEL}")
    print()

    # =====================================================
    # DEBUT DU RUN MLFLOW
    # =====================================================
    # mlflow.start_run() cree un "run" = une execution d'evaluation.
    # Tout ce qu'on log a l'interieur (parametres, metriques, fichiers)
    # est enregistre et consultable dans l'interface MLflow.
    #
    # Le run_name inclut la date pour s'y retrouver facilement.

    run_name = f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    with mlflow.start_run(run_name=run_name):

        # --- LOG DES PARAMETRES ---
        # Les parametres = la CONFIGURATION du RAG au moment de l'evaluation.
        # En les loggant, on peut comparer : "Est-ce que CHUNK_SIZE=300
        # donne de meilleurs resultats que CHUNK_SIZE=500 ?"
        mlflow.log_param("chunk_size", CHUNK_SIZE)
        mlflow.log_param("chunk_overlap", CHUNK_OVERLAP)
        mlflow.log_param("top_k", TOP_K)
        mlflow.log_param("llm_model", LLM_MODEL)
        mlflow.log_param("embedding_model", EMBEDDING_MODEL)
        mlflow.log_param("n_chunks_in_db", n_chunks)
        mlflow.log_param("n_test_questions", len(TEST_SET))

        print(f"MLflow Run demarree : {run_name}")
        print(f"  Parametres logges : CHUNK_SIZE={CHUNK_SIZE}, TOP_K={TOP_K}, LLM={LLM_MODEL}")
        print()

        # --- Evaluer chaque question ---
        all_scores = {
            "faithfulness": [],
            "answer_relevancy": [],
            "context_relevancy": [],
            "correctness": [],
        }

        detailed_results = []

        for i, test in enumerate(TEST_SET):
            question = test["question"]
            expected = test["expected"]

            print(f"[{i+1}/{len(TEST_SET)}] {question}")

            # 1. Generer la reponse RAG
            try:
                rag_result = generate_rag_answer(collection, gemini_client, question)
            except Exception as e:
                print(f"  ERREUR generation : {e}")
                time.sleep(10)
                continue

            answer = rag_result["answer"]
            chunks = rag_result["chunks"]

            print(f"  Reponse : {answer[:100]}...")

            # 2. Evaluer les 4 metriques
            # Pause entre les appels pour respecter le quota Gemini gratuit
            # (5 requetes/minute pour gemini-2.5-flash)
            PAUSE = 15  # secondes entre chaque appel API

            try:
                print("  Evaluation fidelite...")
                faith = eval_faithfulness(gemini_client, question, answer, chunks)
                time.sleep(PAUSE)

                print("  Evaluation pertinence reponse...")
                relevancy = eval_answer_relevancy(gemini_client, question, answer)
                time.sleep(PAUSE)

                print("  Evaluation pertinence contexte...")
                ctx_rel = eval_context_relevancy(gemini_client, question, chunks)
                time.sleep(PAUSE)

                print("  Evaluation justesse...")
                correct = eval_correctness(gemini_client, question, answer, expected)
                time.sleep(PAUSE)

            except Exception as e:
                print(f"  ERREUR evaluation : {e}")
                print(f"  Pause de 30s (quota API)...")
                time.sleep(30)
                continue

            # 3. Stocker les scores
            all_scores["faithfulness"].append(faith["score"])
            all_scores["answer_relevancy"].append(relevancy["score"])
            all_scores["context_relevancy"].append(ctx_rel["score"])
            all_scores["correctness"].append(correct["score"])

            result_entry = {
                "question": question,
                "expected": expected,
                "answer": answer,
                "scores": {
                    "faithfulness": {"score": faith["score"], "reason": faith.get("reason", "")},
                    "answer_relevancy": {"score": relevancy["score"], "reason": relevancy.get("reason", "")},
                    "context_relevancy": {"score": ctx_rel["score"], "reason": ctx_rel.get("reason", "")},
                    "correctness": {"score": correct["score"], "reason": correct.get("reason", "")},
                },
            }
            detailed_results.append(result_entry)

            # --- LOG DES METRIQUES PAR QUESTION DANS MLFLOW ---
            # On utilise "step" pour que MLflow affiche l'evolution par question
            # Comme un graphique : Q1 → Q2 → Q3 → ...
            mlflow.log_metric(f"faithfulness", faith["score"], step=i)
            mlflow.log_metric(f"answer_relevancy", relevancy["score"], step=i)
            mlflow.log_metric(f"context_relevancy", ctx_rel["score"], step=i)
            mlflow.log_metric(f"correctness", correct["score"], step=i)

            avg = (faith["score"] + relevancy["score"] + ctx_rel["score"] + correct["score"]) / 4
            mlflow.log_metric("question_avg_score", avg, step=i)

            print(f"  Scores: F={faith['score']} | R={relevancy['score']} | C={ctx_rel['score']} | J={correct['score']} | Moy={avg:.1f}")
            print()

        # --- Rapport final ---
        print()
        print("=" * 60)
        print("RAPPORT D'EVALUATION")
        print("=" * 60)
        print()

        print("Metriques (score moyen sur 5) :")
        print("-" * 45)

        overall_scores = []
        for metric, scores in all_scores.items():
            if scores:
                avg = sum(scores) / len(scores)
                overall_scores.append(avg)

                # Nom lisible
                names = {
                    "faithfulness": "Fidelite",
                    "answer_relevancy": "Pertinence reponse",
                    "context_relevancy": "Pertinence contexte",
                    "correctness": "Justesse",
                }
                # Barre visuelle
                bar = "█" * int(avg) + "░" * (5 - int(avg))
                print(f"  {names[metric]:<25} {bar}  {avg:.2f}/5")

                # --- LOG DE LA MOYENNE PAR METRIQUE DANS MLFLOW ---
                mlflow.log_metric(f"mean_{metric}", round(avg, 2))

        print("-" * 45)
        if overall_scores:
            global_avg = sum(overall_scores) / len(overall_scores)
            bar = "█" * int(global_avg) + "░" * (5 - int(global_avg))
            print(f"  {'SCORE GLOBAL':<25} {bar}  {global_avg:.2f}/5")

            # --- LOG DU SCORE GLOBAL DANS MLFLOW ---
            # C'est LA metrique principale pour comparer les runs
            mlflow.log_metric("global_score", round(global_avg, 2))
            mlflow.log_metric("n_questions_evaluated", len(detailed_results))

        print()

        # Interpretation
        if overall_scores:
            global_avg = sum(overall_scores) / len(overall_scores)
            if global_avg >= 4.5:
                print("Interpretation : EXCELLENT - Le RAG fonctionne tres bien !")
            elif global_avg >= 3.5:
                print("Interpretation : BON - Le RAG fonctionne bien, quelques ameliorations possibles.")
            elif global_avg >= 2.5:
                print("Interpretation : MOYEN - Le RAG a besoin d'ameliorations.")
            else:
                print("Interpretation : FAIBLE - Le RAG necessite des corrections importantes.")

            print()
            print("Pistes d'amelioration :")
            for metric, scores in all_scores.items():
                if scores and sum(scores) / len(scores) < 3.5:
                    tips = {
                        "faithfulness": "  -> Le LLM hallucine. Renforce le prompt avec 'base-toi UNIQUEMENT sur le contexte'.",
                        "answer_relevancy": "  -> Les reponses sont hors sujet. Ameliore le prompt systeme.",
                        "context_relevancy": "  -> La recherche ne trouve pas les bons chunks. Essaie d'augmenter TOP_K ou de reduire CHUNK_SIZE.",
                        "correctness": "  -> Les reponses ne correspondent pas aux attendus. Verifie le contenu scrape.",
                    }
                    print(tips[metric])

        # --- Sauvegarder les resultats ---
        output = {
            "summary": {
                metric: {
                    "mean": sum(scores) / len(scores) if scores else 0,
                    "scores": scores,
                }
                for metric, scores in all_scores.items()
            },
            "detailed_results": detailed_results,
        }

        output_file = str(BASE_DIR / "data" / "evaluation_results.json")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

        # --- LOG DE L'ARTEFACT DANS MLFLOW ---
        # On sauvegarde le fichier JSON complet comme "artefact" du run.
        # Comme ca, on peut telecharger les resultats detailles
        # directement depuis l'interface MLflow.
        mlflow.log_artifact(output_file, artifact_path="evaluation")

        print(f"\nResultats detailles sauvegardes dans : {output_file}")

        # Resume MLflow
        run = mlflow.active_run()
        print()
        print("=" * 60)
        print("MLFLOW - RUN ENREGISTREE")
        print("=" * 60)
        print(f"  Run ID    : {run.info.run_id}")
        print(f"  Run Name  : {run_name}")
        print(f"  Experiment: {MLFLOW_EXPERIMENT_NAME}")
        print()
        print("Pour voir les resultats dans l'interface MLflow :")
        print(f"  mlflow ui --backend-store-uri file:///{str(MLFLOW_TRACKING_DIR).replace(chr(92), '/')}")
        print("  Puis ouvrir http://localhost:5000")
        print("=" * 60)


if __name__ == "__main__":
    main()
