"""
=== ÉTAPE 1 : SCRAPER LE SITE WEB ===

Ce script visite chaque page du site Horux et en extrait le texte.

POURQUOI Playwright et pas juste "requests" ?
→ Le site Horux est une SPA (Single Page Application).
  Le contenu est chargé par JavaScript APRÈS le chargement de la page.
  Un simple requests.get() ne récupérerait que le squelette HTML vide.
  Playwright ouvre un VRAI navigateur (sans interface graphique) qui exécute
  le JavaScript, attend que le contenu apparaisse, puis on récupère le texte.

AMELIORATION v2 :
- On extrait le contenu SECTION PAR SECTION (pas juste body.inner_text)
- On separe le contenu principal du header/footer/nav
- On ajoute le nom de la page comme prefixe pour donner du contexte aux chunks
- On injecte manuellement les infos de contact (presentes dans le footer de chaque page)

COMMENT ÇA MARCHE :
1. On ouvre un navigateur Chromium en mode "headless" (invisible)
2. Pour chaque URL dans config.py, on visite la page
3. On attend que le JavaScript charge le contenu
4. On extrait le texte section par section
5. On nettoie et on sauvegarde en JSON dans data/raw/
"""

import json
import sys
import io
from datetime import datetime
from playwright.sync_api import sync_playwright
from config import URLS_TO_SCRAPE, RAW_DIR, SCRAPE_WAIT_MS

# Forcer la sortie en UTF-8 sur Windows (sinon les accents/emojis plantent)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

# Informations structurees sur Horux (presentes dans le footer de chaque page)
# On les ajoute comme un "document" supplementaire pour que le RAG les retrouve
COMPANY_INFO = """Informations generales sur Horux ITS :
Horux est une entreprise specialisee dans les solutions de mobilite urbaine intelligente.
Horux a ete fondee en 2020.
Adresse : 59 Rue de Ponthieu, 75008 Paris, France.
Email de contact : contact@horux-its.com
Site web : https://horux-its.com
Pour contacter Horux, vous pouvez envoyer un email a contact@horux-its.com ou utiliser le formulaire de contact sur le site horux-its.com/contact.
Solutions proposees : HX System (produit principal), THOT (hyperviseur de mobilite), Equipements ITS, Services de conseil en mobilite.
"""

# Noms lisibles pour chaque page (utilises comme prefixe dans le contenu)
PAGE_NAMES = {
    "https://www.horux-its.com/": "Page Accueil",
    "https://www.horux-its.com/product": "Page Produits - HX System",
    "https://www.horux-its.com/services": "Page Services",
    "https://www.horux-its.com/thot": "Page THOT - Hyperviseur de mobilite",
    "https://www.horux-its.com/equipementITS": "Page Equipements ITS",
    "https://www.horux-its.com/contact": "Page Contact",
    "https://www.horux-its.com/blog": "Page Blog",
}


def clean_content(raw_text: str, page_name: str) -> str:
    """
    Nettoie le texte brut extrait de la page.

    1. Supprime le header de navigation (repete sur chaque page)
    2. Supprime le footer (repete sur chaque page)
    3. Ajoute le nom de la page comme prefixe
    """
    lines = [line.strip() for line in raw_text.split("\n") if line.strip()]

    # Supprimer les lignes du header de navigation
    # (ces lignes apparaissent en haut de chaque page)
    nav_items = {"Produits", "Services", "Blog", "Contact", "Demander une démo"}

    # Trouver ou commence le vrai contenu (apres la nav)
    start_idx = 0
    for i, line in enumerate(lines):
        if line in nav_items:
            start_idx = i + 1
        else:
            # Des qu'on trouve une ligne qui n'est pas dans la nav, on arrete
            if start_idx > 0:
                break

    # Trouver ou commence le footer
    # Le footer commence generalement par "Smater system" ou "Contacts"
    end_idx = len(lines)
    footer_markers = ["Smater system", "Contacts", "Mentions légales",
                      "Politique de confidentialité", "Politique de cookies",
                      "© 2025 Horux", "© 2024 Horux"]
    for i, line in enumerate(lines):
        if any(marker in line for marker in footer_markers):
            end_idx = i
            break

    # Extraire le contenu principal (entre la nav et le footer)
    main_lines = lines[start_idx:end_idx]
    main_content = "\n".join(main_lines)

    # Ajouter le nom de la page comme prefixe pour donner du contexte
    return f"[{page_name}]\n{main_content}"


def scrape_page(page, url: str) -> dict:
    """
    Visite une URL et retourne son contenu sous forme de dictionnaire.
    """
    print(f"  Visite de : {url}")

    page.goto(url, wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(SCRAPE_WAIT_MS)

    title = page.title()
    raw_content = page.inner_text("body")

    # Nettoyer avec le nom de la page
    page_name = PAGE_NAMES.get(url, url)
    content = clean_content(raw_content, page_name)

    return {
        "url": url,
        "title": title,
        "content": content,
        "scraped_at": datetime.now().isoformat(),
    }


def main():
    """Fonction principale qui orchestre le scraping."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("SCRAPING DU SITE HORUX ITS (v2)")
    print("=" * 50)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()

        results = []

        for url in URLS_TO_SCRAPE:
            try:
                data = scrape_page(page, url)
                results.append(data)

                path_part = url.rstrip("/").split("/")[-1]
                if not path_part or path_part == "horux-its.com":
                    path_part = "accueil"

                filepath = RAW_DIR / f"{path_part}.json"

                with open(filepath, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)

                print(f"  ✓ Sauvegardé : {filepath.name} ({len(data['content'])} caractères)")

            except Exception as e:
                print(f"  ✗ Erreur sur {url}: {e}")

        browser.close()

    # Sauvegarder les infos structurees de l'entreprise
    # comme un document supplementaire
    info_data = {
        "url": "https://horux-its.com (informations generales)",
        "title": "Informations generales Horux ITS",
        "content": COMPANY_INFO,
        "scraped_at": datetime.now().isoformat(),
    }
    info_path = RAW_DIR / "infos_entreprise.json"
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info_data, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Sauvegardé : infos_entreprise.json (infos structurées)")

    results.append(info_data)

    print(f"\n{'=' * 50}")
    print(f"Scraping terminé ! {len(results)} documents récupérés.")
    print(f"Fichiers dans : {RAW_DIR}")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
