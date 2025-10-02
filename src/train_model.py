import os, argparse, joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

def load_data(ratings_path, movies_path):
    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path)
    return ratings, movies

def build_user_item_matrix(ratings):
    users = ratings['userId'].unique()
    items = ratings['movieId'].unique()
    user_map = {u:i for i,u in enumerate(users)}
    item_map = {i:idx for idx,i in enumerate(items)}
    row = ratings['userId'].map(user_map)
    col = ratings['movieId'].map(item_map)
    data = ratings['rating'].astype(float)
    mat = csr_matrix((data, (row, col)), shape=(len(users), len(items)))
    return mat, user_map, item_map, users, items

def train_cf(mat, n_components=50):
    print('Training TruncatedSVD (matrix factorization) ...')
    svd = TruncatedSVD(n_components=min(n_components, min(mat.shape)-1), random_state=42)
    user_factors = svd.fit_transform(mat)
    item_factors = svd.components_.T  # items x latent
    user_factors = normalize(user_factors)
    item_factors = normalize(item_factors)
    return svd, user_factors, item_factors

def save_models(output_dir, svd, user_factors, item_factors, user_map, item_map, users, items):
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(svd, os.path.join(output_dir,'cf_svd.pkl'))
    joblib.dump(user_factors, os.path.join(output_dir,'user_factors.pkl'))
    joblib.dump(item_factors, os.path.join(output_dir,'item_factors.pkl'))
    joblib.dump(user_map, os.path.join(output_dir,'user_map.pkl'))
    joblib.dump(item_map, os.path.join(output_dir,'item_map.pkl'))
    joblib.dump(list(users), os.path.join(output_dir,'users.pkl'))
    joblib.dump(list(items), os.path.join(output_dir,'items.pkl'))
    print('Saved models to', output_dir)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ratings', default='data/ratings.csv')
    parser.add_argument('--movies', default='data/movies.csv')
    parser.add_argument('--n_components', type=int, default=50)
    parser.add_argument('--output_dir', default='models')
    args = parser.parse_args()

    ratings, movies = load_data(args.ratings, args.movies)
    mat, user_map, item_map, users, items = build_user_item_matrix(ratings)
    svd, user_factors, item_factors = train_cf(mat, n_components=args.n_components)
    save_models(args.output_dir, svd, user_factors, item_factors, user_map, item_map, users, items)

if __name__ == '__main__':
    main()
