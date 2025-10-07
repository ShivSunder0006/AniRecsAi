# embed_cache.py
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[EmbedCache] Using device: {device}")

model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)

DATA_CSV = "anime_data_enriched.csv"
OUT_FILE = "anime_embeddings.pt"

print("[EmbedCache] Loading dataset...")
df = pd.read_csv(DATA_CSV)

# Handle missing columns safely
def safe_col(df, col):
    return df[col].fillna("").astype(str) if col in df.columns else ""

print(f"[EmbedCache] Columns in dataset: {list(df.columns)}")

# Build text field (combine all useful metadata)
df["embed_text"] = (
    safe_col(df, "genres") + " " +
    safe_col(df, "themes") + " " +
    safe_col(df, "studios") + " " +
    safe_col(df, "synopsis") + " " +
    safe_col(df, "title") + " " +
    safe_col(df, "title_english") + " " +
    safe_col(df, "title_romaji")
)

print("[EmbedCache] Example embed text:")
print(df["embed_text"].iloc[0][:300])

print("[EmbedCache] Encoding embeddings...")
embeddings = model.encode(
    df["embed_text"].tolist(),
    convert_to_tensor=True,
    device=device,
    show_progress_bar=True
)

print(f"[EmbedCache] Saving embeddings to {OUT_FILE}...")
torch.save({
    "embeddings": embeddings.cpu(),
    "ids": df["mal_id"].tolist() if "mal_id" in df.columns else list(range(len(df)))
}, OUT_FILE)

print("[EmbedCache] Done! 🎉")
