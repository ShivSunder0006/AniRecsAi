"""
Fetch anime data from Jikan API and save to anime_data.csv
"""

import time, csv, os, sys, requests
from typing import Dict, Any, List

JIKAN_BASE = "https://api.jikan.moe/v4"
CACHE_CSV = "anime_data.csv"


def _extract_fields(item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "mal_id": item.get("mal_id"),
        "title": item.get("title"),
        "genres": ", ".join([g.get("name") for g in item.get("genres", []) if g.get("name")]),
        "themes": ", ".join([t.get("name") for t in item.get("themes", []) if t.get("name")]),
        "studios": ", ".join([s.get("name") for s in item.get("studios", []) if s.get("name")]),
        "score": item.get("score"),
        "popularity": item.get("popularity"),
        "synopsis": item.get("synopsis", ""),
    }


def fetch_top_anime(max_items: int = 5000, out_csv: str = CACHE_CSV) -> str:
    per_page, rows, page = 25, [], 1
    while len(rows) < max_items:
        url = f"{JIKAN_BASE}/top/anime"
        params = {"filter": "bypopularity", "page": page}
        try:
            resp = requests.get(url, params=params, timeout=30)
            if resp.status_code == 429:
                time.sleep(5); continue
            resp.raise_for_status()
            data = resp.json().get("data", [])
        except requests.RequestException:
            time.sleep(5); continue
        if not data: break
        for item in data:
            rows.append(_extract_fields(item))
            if len(rows) >= max_items: break
        page += 1; time.sleep(0.6)

    fieldnames = ["mal_id", "title", "genres", "themes", "studios", "score", "popularity", "synopsis"]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(rows)
    return out_csv


if __name__ == "__main__":
    max_items = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 5000
    print(f"Fetching top {max_items} anime...")
    out = fetch_top_anime(max_items)
    print(f"Saved to {os.path.abspath(out)}")
