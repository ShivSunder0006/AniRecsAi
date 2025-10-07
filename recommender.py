import pandas as pd
import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from rapidfuzz import process

# Load SentenceTransformer model once (GPU if available)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[Recommender] Using device: {device}")

# Strong semantic model
embedder = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)

# Load cached embeddings
EMBED_FILE = "anime_embeddings.pt"
_cache = torch.load(EMBED_FILE)
dataset_embeddings = _cache["embeddings"].to(device)
dataset_ids = _cache["ids"]

print(f"[Recommender] Loaded {dataset_embeddings.shape[0]} precomputed embeddings.")


# ---------------- Helpers ----------------
def safe_str(x):
    """Convert values safely into strings for display."""
    return str(x) if pd.notna(x) and str(x).strip().lower() != "nan" else ""


def format_row(row):
    """Format one anime row into a dict suitable for UI."""
    return {
        "Title": safe_str(row.get("title_english")) or safe_str(row.get("title")) or "",
        "Episodes": safe_str(row.get("episodes")) or "N/A",
        "Score": safe_str(row.get("score")) or "N/A",
        "Genres": safe_str(row.get("genres")),
        "Description": safe_str(row.get("synopsis"))[:300] + "...",
        "MAL_Link": f"https://myanimelist.net/anime/{row.get('mal_id')}",
        "Image": safe_str(row.get("image_url")),
        "mal_id": row.get("mal_id"),
    }


# ---------------- Embedding Recommendations ----------------
def compute_embedding_recommendations(
    titles, anime_df, num_recs, min_score, min_eps, genre_filter
):
    """Use precomputed dataset embeddings, only encode queries on the fly."""
    # Encode query
    query_embed = embedder.encode(titles, convert_to_tensor=True, device=device)

    # Compute cosine similarity with cached dataset embeddings
    scores = cosine_similarity(
        query_embed.cpu().numpy(), dataset_embeddings.cpu().numpy()
    )[0]
    ranked = np.argsort(scores)[::-1]

    recs = []
    for idx in ranked:
        row = anime_df.iloc[idx]
        if row["title"] in titles:
            continue

        # Apply filters
        if min_score and safe_str(row.get("score")) not in ["", "N/A"]:
            try:
                if float(row.get("score")) < min_score:
                    continue
            except Exception:
                pass
        if min_eps and safe_str(row.get("episodes")) not in ["", "N/A"]:
            try:
                if int(row.get("episodes")) < min_eps:
                    continue
            except Exception:
                pass
        if genre_filter and genre_filter.lower() not in safe_str(row.get("genres")).lower():
            continue

        recs.append(format_row(row))
        if len(recs) >= num_recs:
            break

    return pd.DataFrame(recs), [r["mal_id"] for r in recs]


# ---------------- Main Recommender ----------------
def get_recommendations(
    titles_str,
    anime_df,
    num_recs=15,
    rec_type="hybrid",   # ignored (embedding only now)
    name_type="english",
    min_score=0,
    min_eps=0,
    genre_filter=None,
):
    if not titles_str or not isinstance(titles_str, str):
        return pd.DataFrame(), []

    titles = [t.strip() for t in titles_str.split(",") if t.strip()]

    # Step 1: Franchise matches
    franchise_recs = []
    for query in titles:
        mask = anime_df["title"].str.contains(query, case=False, na=False) | \
               anime_df.get("title_english", pd.Series([], dtype=str)).str.contains(query, case=False, na=False) | \
               anime_df.get("title_romaji", pd.Series([], dtype=str)).str.contains(query, case=False, na=False)

        direct_matches = anime_df[mask]
        for _, row in direct_matches.iterrows():
            franchise_recs.append(format_row(row))

    # Step 2: Embedding-based recommendations
    sim_results, mal_ids = compute_embedding_recommendations(
        titles, anime_df, num_recs, min_score, min_eps, genre_filter
    )

    # Step 3: Franchise pinned first
    final_recs = pd.DataFrame(franchise_recs)
    if not sim_results.empty:
        sim_results = sim_results[~sim_results["Title"].isin(final_recs["Title"])]
        final_recs = pd.concat([final_recs, sim_results]).head(num_recs)

    # Step 4: Fallback (popular anime)
    if final_recs.empty:
        print("[Recommender] Fallback → returning popular anime")
        popular = anime_df.sort_values("popularity", ascending=True).head(num_recs)
        final_recs = popular.apply(format_row, axis=1).tolist()
        final_recs = pd.DataFrame(final_recs)

    return final_recs, final_recs["mal_id"].tolist()
