"""Fetch a real-world field training set disjoint from eval_dataset/manifest.json."""

import io
import json
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

ROOT = Path("/home/mmutuma/projects/vine")
EVAL_MANIFEST = ROOT / "eval_dataset/manifest.json"
OUT_DIR = ROOT / "data/field_train"
HEADERS = {"User-Agent": "ChloroScanTrain/1.0 (https://github.com/lordvine24/MAIZE-LEAF-DISEASE-DETECTIION)"}
SESSION = requests.Session()
SESSION.headers.update(HEADERS)

BAD_TITLE_WORDS = ("conidia", "spore", "micro", "diagram", "cross", "пучок", "drawing", "illustration", "catalogue")


def is_clean_title(title: str) -> bool:
    t = title.lower()
    return not any(w in t for w in BAD_TITLE_WORDS)


def fetch_inat(taxon_name: str, limit: int, page: int = 1) -> list[dict[str, str]]:
    r = SESSION.get(
        "https://api.inaturalist.org/v1/observations",
        params={
            "taxon_name": taxon_name,
            "photos": "true",
            "quality_grade": "research",
            "per_page": min(limit * 2, 50),
            "page": page,
            "order": "desc",
            "order_by": "id",
        },
        timeout=20,
    )
    r.raise_for_status()
    items = []
    for obs in r.json().get("results", []):
        photos = obs.get("photos") or []
        if not photos:
            continue
        url = photos[0].get("url", "").replace("square", "medium")
        if url:
            items.append({"url": url, "title": f"{obs.get('taxon', {}).get('name', taxon_name)} (obs {obs.get('id')})"})
    return items


def fetch_wiki(query: str, limit: int) -> list[dict[str, str]]:
    r = SESSION.get(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": 6,
            "gsrlimit": min(limit * 2, 50),
            "prop": "imageinfo",
            "iiprop": "url|mime",
            "iiurlwidth": 640,
            "format": "json",
        },
        timeout=20,
    )
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})
    items = []
    for p in pages.values():
        infos = p.get("imageinfo") or []
        if not infos:
            continue
        if infos[0].get("mime") not in ("image/jpeg", "image/png"):
            continue
        url = infos[0].get("thumburl") or infos[0].get("url")
        title = p.get("title", "")
        if url and is_clean_title(title):
            items.append({"url": url, "title": title})
    return items


def download_unique(cands: list[dict[str, str]], target_dir: Path, used_urls: set[str], max_count: int) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(target_dir.glob("*.jpg")))
    saved = 0
    for item in cands:
        if existing + saved >= max_count:
            break
        url = item["url"]
        if url in used_urls:
            continue
        used_urls.add(url)
        try:
            resp = SESSION.get(url, timeout=15)
            resp.raise_for_status()
            im = Image.open(io.BytesIO(resp.content))
            im.verify()
            im = Image.open(io.BytesIO(resp.content)).convert("RGB")
            if im.width < 100 or im.height < 100:
                continue
            im.save(target_dir / f"{existing + saved:03d}.jpg", format="JPEG", quality=90)
            saved += 1
            time.sleep(0.08)
        except Exception:
            continue
    return existing + saved


def main() -> None:
    eval_manifest = json.loads(EVAL_MANIFEST.read_text())
    used_urls = {r["url"] for r in eval_manifest}

    specs = [
        ("maize/Daun Sehat", 40, lambda: fetch_inat("Zea mays", 45, page=2) + fetch_wiki("maize leaf green healthy", 20)),
        ("maize/Karat Daun", 40, lambda: fetch_inat("Puccinia sorghi", 45, page=2) + fetch_wiki("corn rust leaf Puccinia", 20)),
        ("maize/Hawar Daun", 40, lambda: fetch_inat("Setosphaeria turcica", 45, page=2) + fetch_wiki("corn leaf blight Exserohilum", 20)),
        ("maize/Bercak Daun", 25, lambda: fetch_wiki("gray leaf spot maize Cercospora", 30) + fetch_wiki("corn gray leaf spot", 20)),
        ("non_maize/monocots", 50, lambda: fetch_inat("Sorghum bicolor", 25, page=2) + fetch_inat("Saccharum officinarum", 20, page=2) + fetch_inat("Oryza sativa", 20, page=2) + fetch_inat("Triticum aestivum", 20, page=2)),
        ("non_maize/other_plants", 50, lambda: fetch_inat("Solanum lycopersicum", 25, page=2) + fetch_inat("Musa acuminata", 20, page=2) + fetch_inat("Capsicum annuum", 20, page=2) + fetch_inat("Taraxacum officinale", 20, page=2)),
        ("non_maize/clutter_and_general", 50, lambda: fetch_wiki("grass lawn texture", 20) + fetch_wiki("green leaves hedge", 20) + fetch_wiki("soil ground dirt", 15) + fetch_wiki("human hand outdoor", 15)),
    ]

    for rel, target_n, fetcher in specs:
        cands = fetcher()
        n = download_unique(cands, OUT_DIR / rel, used_urls, target_n)
        print(f"{rel:<32}: {n} images")


if __name__ == "__main__":
    main()
