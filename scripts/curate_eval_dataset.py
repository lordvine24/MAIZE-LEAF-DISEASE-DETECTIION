"""Curate an online maize and non-maize evaluation dataset from Wikimedia Commons and iNaturalist."""

import io
import json
import os
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

OUT_DIR = Path("/home/mmutuma/projects/vine/eval_dataset")
HEADERS = {"User-Agent": "ChloroScanEval/1.0 (https://github.com/lordvine24/MAIZE-LEAF-DISEASE-DETECTIION)"}
SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def fetch_inaturalist(taxon_name: str, limit: int = 12, extra_params: dict[str, Any] | None = None) -> list[dict[str, str]]:
    params: dict[str, Any] = {
        "taxon_name": taxon_name,
        "photos": "true",
        "quality_grade": "research",
        "per_page": min(limit * 2, 30),
        "order": "desc",
        "order_by": "votes",
    }
    if extra_params:
        params.update(extra_params)
    r = SESSION.get("https://api.inaturalist.org/v1/observations", params=params, timeout=20)
    r.raise_for_status()
    items = []
    for obs in r.json().get("results", []):
        photos = obs.get("photos") or []
        if not photos:
            continue
        url = photos[0].get("url", "").replace("square", "medium")
        if not url:
            continue
        items.append({
            "url": url,
            "source": "inaturalist",
            "title": f"{obs.get('taxon', {}).get('name', taxon_name)} (obs {obs.get('id')})",
        })
        if len(items) >= limit:
            break
    return items


def fetch_wikimedia(query: str, limit: int = 12) -> list[dict[str, str]]:
    r = SESSION.get(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": 6,
            "gsrlimit": min(limit * 3, 40),
            "prop": "imageinfo",
            "iiprop": "url|mime|size",
            "iiurlwidth": 640,
            "format": "json",
        },
        timeout=20,
    )
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})
    items = []
    for page in pages.values():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = info.get("mime", "")
        if mime not in ("image/jpeg", "image/png"):
            continue
        url = info.get("thumburl") or info.get("url")
        if not url:
            continue
        items.append({
            "url": url,
            "source": "wikimedia",
            "title": page.get("title", ""),
        })
        if len(items) >= limit:
            break
    return items


def download_and_verify(items: list[dict[str, str]], category_dir: Path, max_count: int) -> list[dict[str, str]]:
    category_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for idx, item in enumerate(items):
        if len(saved) >= max_count:
            break
        try:
            resp = SESSION.get(item["url"], timeout=20)
            resp.raise_for_status()
            img = Image.open(io.BytesIO(resp.content))
            img.verify()
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            if img.width < 100 or img.height < 100:
                continue
            fname = f"{len(saved):03d}.jpg"
            out_path = category_dir / fname
            img.save(out_path, format="JPEG", quality=92)
            saved.append({
                "path": str(out_path.relative_to(OUT_DIR)),
                "source": item["source"],
                "title": item["title"],
                "url": item["url"],
            })
            time.sleep(0.15)
        except Exception:
            continue
    return saved


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        # Maize categories
        ("maize_healthy", True, "Daun Sehat", lambda: fetch_wikimedia("Zea mays leaf healthy green", 14) + fetch_inaturalist("Zea mays", 8)),
        ("maize_common_rust", True, "Karat Daun", lambda: fetch_wikimedia("Puccinia sorghi maize corn rust leaf", 12) + fetch_inaturalist("Puccinia sorghi", 10)),
        ("maize_northern_blight", True, "Hawar Daun", lambda: fetch_wikimedia("Exserohilum turcicum Setosphaeria turcica corn leaf blight", 12) + fetch_inaturalist("Setosphaeria turcica", 10)),
        ("maize_gray_leaf_spot", True, "Bercak Daun", lambda: fetch_wikimedia("Cercospora zeae-maydis gray leaf spot corn", 14)),
        # Hard non-maize monocots & other plants
        ("non_maize_monocot_leaves", False, None, lambda: fetch_inaturalist("Sorghum bicolor", 6) + fetch_inaturalist("Saccharum officinarum", 5) + fetch_inaturalist("Oryza sativa", 5)),
        ("non_maize_other_plants", False, None, lambda: fetch_inaturalist("Solanum lycopersicum", 6) + fetch_inaturalist("Musa acuminata", 5) + fetch_inaturalist("Taraxacum officinale", 5)),
        # Green clutter & general non-plant objects
        ("non_maize_green_clutter", False, None, lambda: fetch_wikimedia("green grass lawn close up", 7) + fetch_wikimedia("green painted wall texture", 5) + fetch_wikimedia("moss texture green", 5)),
        ("non_maize_general", False, None, lambda: fetch_wikimedia("human hand palm close up", 5) + fetch_wikimedia("soil dirt ground texture", 5) + fetch_wikimedia("smartphone wooden table", 5)),
    ]

    manifest = []
    for cat, is_maize, disease, fetcher in specs:
        print(f"Fetching {cat}...")
        candidates = fetcher()
        saved = download_and_verify(candidates, OUT_DIR / cat, max_count=12)
        print(f"  Saved {len(saved)}/{len(candidates)} images to {cat}")
        for s in saved:
            manifest.append({
                "category": cat,
                "is_maize": is_maize,
                "expected_disease": disease,
                **s,
            })

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nTotal curated images: {len(manifest)} -> {manifest_path}")


if __name__ == "__main__":
    main()
