# recommender.py
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

def load_data(data_dir: Path):
    movie_columns = ["movie_id", "title", "genres"]
    movies_df = pd.read_csv(
        data_dir / "movies.dat",
        sep="::",
        engine="python",
        names=movie_columns,
        encoding="latin1"
    )
    movies_df["movie_id"] = movies_df["movie_id"].astype(int)

    ratings_columns = ["user_id", "movie_id", "rating", "timestamp"]
    ratings_df = pd.read_csv(
        data_dir / "ratings.dat",
        sep="::",
        engine="python",
        names=ratings_columns
    )
    ratings_df[["user_id", "movie_id"]] = ratings_df[["user_id", "movie_id"]].astype(int)

    return movies_df, ratings_df


def build_similarity(ratings_df):
    item_user_df = pd.pivot_table(
        data=ratings_df.drop("timestamp", axis=1),
        index="movie_id",
        columns="user_id",
        values="rating"
    ).fillna(0)

    sim = cosine_similarity(item_user_df.values)

    similarity_df = pd.DataFrame(
        sim,
        index=item_user_df.index,
        columns=item_user_df.index
    )

    return item_user_df, similarity_df


def recommend_similar_item(base_item_id: int, rating_df, movies_df, similarity_df, top_k=10):
    if base_item_id not in rating_df.index:
        raise ValueError("movie_id not found")

    item_sim = similarity_df[base_item_id]

    result = pd.DataFrame({
        "target_item_id": item_sim.index,
        "similarity": item_sim.values
    })

    result = result.merge(
        movies_df,
        left_on="target_item_id",
        right_on="movie_id",
        how="left"
    )

    result = result.sort_values("similarity", ascending=False)

    return result.head(top_k + 1)
