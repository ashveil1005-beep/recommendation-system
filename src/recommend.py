import argparse, joblib, numpy as np, pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

def load_models(models_dir):
    svd = joblib.load(models_dir + '/cf_svd.pkl')
    user_factors = joblib.load(models_dir + '/user_factors.pkl')
    item_factors = joblib.load(models_dir + '/item_factors.pkl')
    user_map = joblib.load(models_dir + '/user_map.pkl')
    item_map = joblib.load(models_dir + '/item_map.pkl')
    users = joblib.load(models_dir + '/users.pkl')
    items = joblib.load(models_dir + '/items.pkl')
    return svd, user_factors, item_factors, user_map, item_map, users, items

def recommend(user_id, top_n, models_dir, movies_path, alpha=0.7):
    svd, user_factors, item_factors, user_map, item_map, users, items = load_models(models_dir)
    movies = pd.read_csv(movies_path)
    if user_id not in user_map:
        raise ValueError(f'User {user_id} not found in trained data.')
    uidx = user_map[user_id]
    uvec = user_factors[uidx].reshape(1, -1)
    collab_scores = (item_factors @ uvec.T).squeeze()
    # content scores fallback to zeros in this simple scaffold
    content_scores = np.zeros(len(items))
    scores = alpha * collab_scores + (1-alpha) * content_scores
    top_idx = np.argsort(-scores)[:top_n]
    recommended_item_ids = [items[i] for i in top_idx]
    id_to_title = dict(zip(movies['movieId'], movies['title']))
    recommendations = [(int(iid), id_to_title.get(int(iid), 'Unknown')) for iid in recommended_item_ids]
    return recommendations

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--user_id', type=int, required=True)
    parser.add_argument('--top_n', type=int, default=10)
    parser.add_argument('--models_dir', default='models')
    parser.add_argument('--movies', default='data/movies.csv')
    args = parser.parse_args()
    recs = recommend(args.user_id, args.top_n, args.models_dir, args.movies)
    print('Top recommendations:')
    for r in recs:
        print(r)

if __name__ == '__main__':
    main()
