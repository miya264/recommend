# app.py
import streamlit as st
from pathlib import Path
import re

from recommender import load_data, build_similarity, recommend_similar_item
from JP_movies import ja_to_en_title, generate_overview_ja, translate_titles_to_ja, genres_to_ja

# --------------------
# 初期設定
# --------------------
st.set_page_config(page_title="映画検索", layout="wide")
st.title("🎬映画検索アプリ")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "ml-1m"

# --------------------
# データ準備（キャッシュ）
# --------------------
@st.cache_data(show_spinner=True)
def prepare():
    movies_df, ratings_df = load_data(DATA_DIR)
    rating_matrix_df, similarity_df = build_similarity(ratings_df)
    return movies_df, rating_matrix_df, similarity_df

movies_df, rating_matrix_df, similarity_df = prepare()

# --------------------
# MovieLens検索用関数
# --------------------
def extract_year(title: str):
    m = re.search(r"\((\d{4})\)", title)
    return int(m.group(1)) if m else None

def search_movielens(movies_df, query_en, year=None, limit=30):
    if not query_en:
        return movies_df.iloc[0:0]
    mask = movies_df["title"].str.lower().str.contains(query_en.lower(), na=False)
    candidates = movies_df[mask].copy()
    candidates["year"] = candidates["title"].apply(extract_year)

    if year:
        candidates["year_match"] = candidates["year"] == year
        candidates = candidates.sort_values("year_match", ascending=False)

    return candidates.head(limit)

# --------------------
# UI：日本語検索
# --------------------
query_ja = st.text_input("映画タイトルを日本語で入力してください", placeholder="例：トイ・ストーリー")
top_k = st.slider("おすすめ件数", 3, 20, 10)

if not query_ja:
    st.stop()

with st.spinner("日本語タイトルを英語に変換中..."):
    conv = ja_to_en_title(query_ja)
    query_en = conv["query_en"]
    year = conv["year"]

st.write("🔎 検索用英語タイトル：", query_en)

candidates = search_movielens(movies_df, query_en, year)

if candidates.empty:
    st.error("MovieLens内に該当作品が見つかりませんでした")
    st.stop()

selected = st.selectbox(
    "候補から作品を選択してください",
    options=candidates.itertuples(),
    format_func=lambda x: f"{x.title} ｜ {genres_to_ja(x.genres)}"
)

base_movie_id = int(selected.movie_id)

# --------------------
# GPT概要生成（日本語）
# --------------------
with st.spinner("映画概要を生成中..."):
    overview_ja = generate_overview_ja(title_en=selected.title, genres=selected.genres)

st.subheader("🎥 選択した映画")
st.markdown(f"**タイトル（英語）**：{selected.title}")
st.markdown(f"**ジャンル（日本語）**：{genres_to_ja(selected.genres)}")
st.markdown("**概要（生成）**")
st.write(overview_ja)
st.caption("※ タイトルは生成AIが訳したものです。間違っている可能性があります。")
st.caption("※ この概要はジャンル情報をもとに生成AIが作成したものです。")

# --------------------
# レコメンド
# --------------------
if st.button("この映画に似た作品を探す"):
    rec_df = recommend_similar_item(
        base_item_id=base_movie_id,
        rating_df=rating_matrix_df,
        movies_df=movies_df,
        similarity_df=similarity_df,
        top_k=top_k
    )

    rec_df = rec_df[rec_df["target_item_id"] != base_movie_id].head(top_k).copy()

    # genres 日本語化
    rec_df["genres_ja"] = rec_df["genres"].apply(genres_to_ja)

    # title 日本語化（まとめて1回で翻訳）
    with st.spinner("おすすめタイトルを日本語に変換中..."):
        mapping = translate_titles_to_ja(rec_df["title"].tolist())
    rec_df["title_ja"] = rec_df["title"].map(mapping).fillna(rec_df["title"])

    # セッションに保持（後で選択→概要表示するため）
    st.session_state["rec_df"] = rec_df

# --------------------
# おすすめ一覧の表示（セッションから）
# --------------------
if "rec_df" in st.session_state:
    rec_df = st.session_state["rec_df"]

    st.subheader("🎯 おすすめ映画（日本語）")
    st.dataframe(
        rec_df[["title_ja", "genres_ja", "similarity"]],
        use_container_width=True
    )
    st.caption("※ タイトルは生成AIが訳したものです。間違っている可能性があります。")

    st.divider()

    # --------------------
    # 「クリック」代替：選択UI
    # --------------------
    st.subheader("📌 気になる作品を選ぶと概要が表示されます")

    # 表示用の選択肢（日本語タイトル）
    options = list(rec_df["title_ja"].values)

    selected_title_ja = st.selectbox(
        "おすすめ一覧から1つ選択",
        options=options
    )

    # 選ばれた行を取得
    row = rec_df[rec_df["title_ja"] == selected_title_ja].iloc[0]
    selected_title_en = row["title"]
    selected_genres_en = row["genres"]
    selected_genres_ja = row["genres_ja"]

    # 概要生成（キャッシュ推奨：同じ作品で毎回課金しないため）
    @st.cache_data(show_spinner=False)
    def cached_overview(title_en: str, genres: str) -> str:
        return generate_overview_ja(title_en=title_en, genres=genres)

    with st.spinner("概要を生成中..."):
        overview = cached_overview(selected_title_en, selected_genres_en)

    st.markdown(f"### 🎬 {selected_title_ja}")
    st.markdown(f"**ジャンル**：{selected_genres_ja}")
    st.markdown("**概要（生成）**")
    st.write(overview)
    st.caption("※ 概要はジャンル情報等をもとに生成AIが作成したものです。")



    # 参考：英語も見たい場合はコメントアウト解除
    # st.subheader("参考：英語タイトル")
    # st.dataframe(rec_df[["title", "genres", "similarity"]], use_container_width=True)
