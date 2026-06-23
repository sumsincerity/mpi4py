import os

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RATINGS_PATH = os.path.join(PROJECT_ROOT, "ratings.csv")
MOVIES_PATH = os.path.join(PROJECT_ROOT, "movies.csv")


class Dataset:
    def __init__(self, ratings, user_ids, movie_ids, movie_titles):
        self.R = ratings
        self.user_ids = user_ids
        self.movie_ids = movie_ids
        self.movie_titles = movie_titles

        self.user_index = {uid: i for i, uid in enumerate(user_ids)}
        self.movie_index = {mid: i for i, mid in enumerate(movie_ids)}

    @property
    def n_users(self):
        return self.R.shape[0]

    @property
    def n_items(self):
        return self.R.shape[1]

    def title(self, movie_id):
        return self.movie_titles.get(movie_id, f"movieId={movie_id}")


def load_dataset(ratings_path=RATINGS_PATH, movies_path=MOVIES_PATH):
    ratings_df = pd.read_csv(ratings_path)

    user_ids = np.sort(ratings_df["userId"].unique())
    movie_ids = np.sort(ratings_df["movieId"].unique())

    user_index = {uid: i for i, uid in enumerate(user_ids)}
    movie_index = {mid: i for i, mid in enumerate(movie_ids)}

    rows = ratings_df["userId"].map(user_index).to_numpy()
    cols = ratings_df["movieId"].map(movie_index).to_numpy()
    vals = ratings_df["rating"].to_numpy(dtype=np.float64)

    R = csr_matrix((vals, (rows, cols)), shape=(len(user_ids), len(movie_ids)))

    movie_titles = {}
    if os.path.exists(movies_path):
        movies_df = pd.read_csv(movies_path)
        movie_titles = dict(zip(movies_df["movieId"], movies_df["title"]))

    return Dataset(R, user_ids, movie_ids, movie_titles)
