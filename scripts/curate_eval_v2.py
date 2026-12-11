"""Curate a fresh, unseen, contact-sheet-verified evaluation benchmark (eval_dataset_v2/)."""

import io
import json
import time
from pathlib import Path

import requests
from PIL import Image, ImageDraw

ROOT = Path("/home/mmutuma/projects/vine")
OUT_DIR = ROOT / "eval_dataset_v2"
HEADERS = {"User-Agent": "ChloroScanEvalV2/1.0"}
SESSION = requests.Session()
SESSION.headers.update(HEADERS)

BAD_WORDS = (
    "conidia", "spore", "micro", "stomata", "diagram", "cross", "drawing",
    "illustration", "catalogue", "cob", "ear", "kernel", "seed", "tassel",
    "root", "silage", "harvest", "tractor", "flower", "pollen", "husk",
)


def clean_title(title: str) -> bool:
    t = title.lower()
    return not any(w in t for w in BAD_WORDS)


def fetch_wiki(query: str, limit: int = 20) -> list[dict[str, str]]:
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
    out = []
    for p in pages.values():
        infos = p.get("imageinfo") or []
        if not infos:
            continue
        if infos[0].get("mime") not in ("image/jpeg", "image/png"):
            continue
        url = infos[0].get("thumburl") or infos[0].get("url")
        title = p.get("title", "")
        if url and clean_title(title):
            out.append({"url": url, "source": "wikimedia", "title": title})
    return out


def fetch_inat(q: str, taxon_name: str | None = None, limit: int = 20, page: int = 3) -> list[dict[str, str]]:
    params = {
        "photos": "true",
        "quality_grade": "research",
        "per_page": min(limit * 2, 40),
        "page": page,
        "order": "desc",
        "order_by": "votes",
    }
    if taxon_name:
        params["taxon_name"] = taxon_name
    else:
        params["q"] = q
    r = SESSION.get("https://api.inaturalist.org/v1/observations", params=params, timeout=20)
    r.raise_for_status()
    out = []
    for obs in r.json().get("results", []):
        photos = obs.get("photos") or []
        if not photos:
            continue
        url = photos[0].get("url", "").replace("square", "medium")
        if url:
            out.append({"url": url, "source": "inaturalist", "title": f"{obs.get('taxon', {}).get('name', q)} (obs {obs.get('id')})"})
    return out


def make_contact_sheet(img_paths: list[Path], out_path: Path) -> None:
    if not img_paths:
        return
    cols = 4
    rows = (len(img_paths) + cols - 1) // cols
    thumb = 200
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    for idx, p in enumerate(img_paths):
        r, c = divmod(idx, cols)
        with Image.open(p) as im:
            im = im.convert("RGB").resize((thumb, thumb), Image.BILINEAR)
        sheet.paste(im, (c * thumb, r * thumb))
        draw.rectangle([c * thumb, r * thumb, c * thumb + 55, r * thumb + 22], fill=(0, 0, 0))
        draw.text((c * thumb + 4, r * thumb + 4), p.stem, fill=(255, 255, 0))
    sheet.save(out_path, format="JPEG", quality=88)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    used_urls = set()
    for mpath in [ROOT / "eval_dataset/manifest.json"]:
        if mpath.exists():
            used_urls.update(r["url"] for r in json.loads(mpath.read_text()))

    specs = [
        ("maize_healthy", True, "Daun Sehat", lambda: fetch_wiki("healthy maize leaf", 20) + fetch_wiki("corn leaf green", 20) + fetch_wiki("Zea mays foliage", 15)),
        ("maize_common_rust", True, "Karat Daun", lambda: fetch_wiki("common rust maize leaf", 20) + fetch_inat("Puccinia sorghi", "Puccinia sorghi", 15, page=3)),
        ("maize_northern_blight", True, "Hawar Daun", lambda: fetch_wiki("northern corn leaf blight", 20) + fetch_inat("Setosphaeria turcica", "Setosphaeria turcica", 15, page=3)),
        ("maize_gray_leaf_spot", True, "Bercak Daun", lambda: fetch_wiki("gray leaf spot maize", 20) + fetch_wiki("Cercospora zeae-maydis", 20)),
        ("non_maize_monocots", False, None, lambda: fetch_inat("", "Sorghum halepense", 10, page=1) + fetch_inat("", "Pennisetum purpureum", 10, page=1) + fetch_inat("", "Zea", 0) if False else fetch_inat("", "Sorghum halepense", 10, page=1) + fetch_inat("", "Panicum virgatum", 10, page=1) + fetch_inat("", "Phalaris arundinacea", 10, page=1)),
        ("non_maize_other_plants", False, None, lambda: fetch_inat("", "Phaseolus vulgaris", 10, page=1) + fetch_inat("", "Glycine max", 10, page=1) + fetch_inat("", "Helianthus annuus", 10, page=1)),
        ("non_maize_green_clutter", False, None, lambda: fetch_wiki("green lawn grass", 12) + fetch_wiki("green fern foliage", 12) + fetch_wiki("green painted metal", 10)),
        ("non_maize_general", False, None, lambda: fetch_wiki("brown soil earth", 10) + fetch_wiki("wooden fence texture", 10) + fetch_wiki("farmer hand", 10)),
    ]

    manifest = []
    sheets_dir = OUT_DIR / "_contact_sheets"
    sheets_dir.mkdir(exist_ok=True)

    for cat, is_maize, disease, fetcher in specs:
        cands = fetcher()
        cat_dir = OUT_DIR / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        saved_paths = []
        for item in cands:
            if len(saved_paths) >= 12:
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
                if im.width < 120 or im.height < 120:
                    continue
                out_p = cat_dir / f"{len(saved_paths):03d}.jpg"
                im.save(out_p, format="JPEG", quality=92)
                saved_paths.append(out_p)
                manifest.append({
                    "category": cat,
                    "is_maize": is_maize,
                    "expected_disease": disease,
                    "path": str(out_p.relative_to(OUT_DIR)),
                    "source": item["source"],
                    "title": item["title"],
                    "url": url,
                })
                time.sleep(0.08)
            except Exception:
                continue
        make_contact_sheet(saved_paths, sheets_dir / f"{cat}.jpg")
        print(f"{cat:<26}: {len(saved_paths)} images")

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Total eval_dataset_v2 images: {len(manifest)}")


if __name__ == "__main__":
    main()
