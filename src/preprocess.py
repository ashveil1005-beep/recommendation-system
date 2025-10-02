import os, argparse, zipfile, io
import pandas as pd
import requests

ML100K_URL = 'http://files.grouplens.org/datasets/movielens/ml-100k.zip'

def download_and_extract(dest='data'):
    os.makedirs(dest, exist_ok=True)
    print('Downloading MovieLens 100k (ml-100k)...')
    r = requests.get(ML100K_URL)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    print('Extracting...')
    z.extractall(dest)
    print('Extracted to', dest)

def convert_to_csv(ml_dir='data/ml-100k', out_dir='data'):
    # u.data: user id | item id | rating | timestamp
    udata = os.path.join(ml_dir, 'u.data')
    uitem = os.path.join(ml_dir, 'u.item')
    if not os.path.exists(udata) or not os.path.exists(uitem):
        raise FileNotFoundError('Expected MovieLens files not found under ' + ml_dir)
    # ratings
    ratings = pd.read_csv(udata, sep='\t', names=['userId','movieId','rating','timestamp'], encoding='latin-1')
    ratings.to_csv(os.path.join(out_dir,'ratings.csv'), index=False)
    # movies: parse u.item (pipe separated)
    movies = pd.read_csv(uitem, sep='|', header=None, encoding='latin-1', engine='python')
    cols = ['movieId','title','release_date','video_release_date','imdb_url'] + [f'genre_{i}' for i in range(19)]
    movies.columns = cols
    genre_cols = [c for c in movies.columns if c.startswith('genre_')]
    def genres_from_row(r):
        gids = [i for i,c in enumerate(genre_cols) if r[c]==1]
        return '|'.join(map(str,gids))
    movies['genres'] = movies.apply(genres_from_row, axis=1)
    movies[['movieId','title','genres']].to_csv(os.path.join(out_dir,'movies.csv'), index=False)
    print('Wrote ratings.csv and movies.csv to', out_dir)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--download', action='store_true', help='Download MovieLens 100k')
    parser.add_argument('--data_dir', default='data', help='Data directory to use')
    args = parser.parse_args()
    if args.download:
        download_and_extract(args.data_dir)
    convert_to_csv(os.path.join(args.data_dir,'ml-100k'), args.data_dir)

if __name__ == '__main__':
    main()
