import os, traceback, io, random
import gradio as gr
import pandas as pd
from recommender import get_recommendations
from mal_api import generate_authorization_url, exchange_code_for_token, add_plan_to_watch
from rapidfuzz import process

DATA_CSV = "anime_data_enriched.csv"


# ---------------- Data Loader ----------------
def _load_dataset(csv_path: str = DATA_CSV) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset '{csv_path}' not found. Run data_enricher.py first.")
    return pd.read_csv(csv_path)


# ---------------- Callbacks ----------------
def ui_generate_recs(titles, df_json, num_recs, rec_type, name_type, min_score, min_eps, genre_filter):
    try:
        anime_df = pd.read_json(io.StringIO(df_json), orient="table")
        rec_df, mal_ids = get_recommendations(
            titles, anime_df,
            num_recs=num_recs,
            rec_type=rec_type,
            name_type=name_type,
            min_score=min_score,
            min_eps=min_eps,
            genre_filter=genre_filter
        )

        gallery_items = [(row["Image"], row["Title"]) for _, row in rec_df.iterrows() if row["Image"]]
        state = {"mal_ids": mal_ids, "rec_data": rec_df.to_dict("records")}
        return gallery_items, state

    except Exception as e:
        return [], {}


def ui_select_gallery(evt: gr.SelectData, rec_state):
    """Triggered when user clicks an image in gallery"""
    if not rec_state or "rec_data" not in rec_state:
        return "⚠️ No recommendation data available."

    idx = evt.index
    try:
        anime = rec_state["rec_data"][idx]
        img = anime.get("Image", "")
        title = anime.get("Title", "Unknown")
        score = anime.get("Score", "N/A")
        episodes = anime.get("Episodes", "N/A")
        genres = anime.get("Genres", "N/A")
        desc = anime.get("Description", "No description available.")
        mal_link = anime.get("MAL_Link", "")

        # LiveChart-style preview card
        details = f"""
        <div style="display:flex; gap:20px; align-items:flex-start;">
            <img src="{img}" alt="Poster"
                 style="width:220px; border-radius:10px;
                        box-shadow:0 4px 12px rgba(0,0,0,0.5);" />
            <div style="flex:1;">
                <h2 style="margin:0; font-size:1.6em; color:#38bdf8;">{title}</h2>
                <p style="margin:6px 0; font-size:1em; color:#f472b6;">
                    ⭐ Score: <b>{score}</b> | 🎬 Episodes: <b>{episodes}</b>
                </p>
                <p style="margin:4px 0; font-size:0.95em; color:#94a3b8;">
                    🎭 Genres: {genres}
                </p>
                <p style="margin-top:10px; font-size:1em; line-height:1.4; color:#e2e8f0;">
                    {desc}
                </p>
                <p>
                    <a href="{mal_link}" target="_blank"
                       style="color:#38bdf8; font-weight:bold;">
                       🔗 View on MyAnimeList
                    </a>
                </p>
            </div>
        </div>
        """
        return details
    except Exception as e:
        return f"⚠️ Error displaying details: {e}"


# ---------------- Smart Search ----------------
def suggest_titles(query, all_titles):
    if not query or len(query) < 2:
        return []
    matches = process.extract(query, all_titles, limit=5)
    return [m[0] for m in matches]


def lucky_pick(all_titles):
    return random.choice(all_titles) if all_titles else ""


# ---------------- MAL Auth ----------------
def ui_get_auth_link():
    try:
        url, state = generate_authorization_url()
        md = f"**1) Authorize →** [{url}]({url})\n\n**2) After login**, copy the `code` param and paste below."
        return md, state
    except Exception as e:
        return f"Error generating authorization URL: {e}", ""


def ui_sync_to_mal(auth_code, rec_state):
    if not auth_code or not str(auth_code).strip():
        return "Please paste the authorization code."
    mal_ids = rec_state.get("mal_ids") if isinstance(rec_state, dict) else None
    if not mal_ids:
        return "No recommendations available. Generate them first."
    try:
        token = exchange_code_for_token(str(auth_code).strip())
        access_token = token.get("access_token")
        if not access_token:
            return f"Failed to get token: {token}"
        successes, failures = add_plan_to_watch(access_token, mal_ids)
        return f"✅ Added {len(successes)} anime, ⚠️ {len(failures)} failed"
    except Exception as e:
        return f"Error syncing: {e}\n\n{traceback.format_exc()}"


# ---------------- Build UI ----------------
def build_app() -> gr.Blocks:
    anime_df = _load_dataset()
    df_json = anime_df.to_json(orient="table")

    # Build title list for autocomplete + lucky
    all_titles = pd.concat([
        anime_df["title"].dropna(),
        anime_df.get("title_english", pd.Series(dtype=str)).dropna(),
        anime_df.get("title_romaji", pd.Series(dtype=str)).dropna()
    ]).dropna().unique().tolist()

    with gr.Blocks(css="""
        body {background: radial-gradient(circle at top, #1f2937, #0f172a); color: #f9fafb;}
        h1 {text-align:center; font-size:3em; background:linear-gradient(to right,#38bdf8,#f472b6);
            -webkit-background-clip:text; -webkit-text-fill-color:transparent;}
        .card {background:#111827; padding:20px; border-radius:16px;
            box-shadow:0 4px 20px rgba(56,189,248,0.25);}
        .search-bar input {width:100%!important; padding:14px 20px!important; font-size:18px!important;
            border-radius:25px!important; background:#fff!important; color:#111!important;}
        .chip {display:inline-block; background:#38bdf8; color:#111; padding:6px 12px;
            margin:4px; border-radius:16px; cursor:pointer; font-weight:bold;}
    """, title="AniRecs AI") as demo:

        gr.Markdown("# 🎌 AniRecs AI")
        gr.Markdown("### *Smart Anime Recommender with Gallery & MAL sync*")

        rec_state = gr.State({})
        dataset_state = gr.State(df_json)

        with gr.Tab("✨ Recommender"):
            with gr.Row():
                with gr.Column(scale=1):
                    with gr.Group(elem_classes="card"):
                        gr.Markdown("### 🔍 Smart Search")
                        titles_in = gr.Textbox(
                            label="Search Anime",
                            placeholder="Type anime names (e.g., One Piece, Demon Slayer)...",
                            lines=1, elem_classes="search-bar"
                        )
                        lucky_btn = gr.Button("🍀 I'm Feeling Lucky")
                        suggest_md = gr.HTML("<i>Start typing to see suggestions...</i>")

                        num_recs_in = gr.Slider(5, 30, value=15, step=1, label="Number of Recommendations")
                        rec_type_in = gr.Dropdown(["hybrid","same_story","same_genre"], value="hybrid", label="Recommendation Type")
                        name_type_in = gr.Dropdown(["english","romaji"], value="english", label="Title Type")
                        min_score_in = gr.Slider(0, 10, value=0, step=0.1, label="Minimum Score")
                        min_eps_in = gr.Slider(0, 500, value=0, step=1, label="Minimum Episodes")
                        genre_filter_in = gr.Textbox(label="Genre Filter", placeholder="e.g., Action, Comedy")
                        gen_btn = gr.Button("✨ Get Recommendations")

                with gr.Column(scale=2):
                    with gr.Group(elem_classes="card"):
                        gallery_out = gr.Gallery(columns=4, height=400, label="Recommendations Gallery")
                    with gr.Group(elem_classes="card"):
                        preview_md = gr.Markdown("Click a poster to view details here.")

        with gr.Tab("🔗 Add to MyAnimeList"):
            with gr.Group(elem_classes="card"):
                gr.Markdown("### 🔑 Sync Recommendations to MAL")
                auth_md = gr.Markdown("Click 'Generate Auth Link' to start.")
                auth_btn = gr.Button("Generate Auth Link")
                state_label = gr.Label(visible=False)
                code_in = gr.Textbox(label="Paste authorization code")
                sync_btn = gr.Button("📌 Sync to MAL")
                sync_msg = gr.Textbox(label="Status", interactive=False)

        # Events
        def update_suggestions(query):
            matches = suggest_titles(query, all_titles)
            if not matches:
                return "<i>No suggestions...</i>"
            chips = " ".join([f"<span class='chip' onclick='document.querySelector(\"textarea\").value=\"{m}\"'>{m}</span>" for m in matches])
            return chips

        titles_in.change(fn=update_suggestions, inputs=[titles_in], outputs=[suggest_md])
        lucky_btn.click(fn=lambda: lucky_pick(all_titles), outputs=[titles_in])

        gen_btn.click(
            fn=ui_generate_recs,
            inputs=[titles_in, dataset_state, num_recs_in, rec_type_in, name_type_in, min_score_in, min_eps_in, genre_filter_in],
            outputs=[gallery_out, rec_state]
        )
        gallery_out.select(fn=ui_select_gallery, inputs=[rec_state], outputs=[preview_md])

        auth_btn.click(fn=ui_get_auth_link, outputs=[auth_md, state_label])
        sync_btn.click(fn=ui_sync_to_mal, inputs=[code_in, rec_state], outputs=[sync_msg])

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch()
