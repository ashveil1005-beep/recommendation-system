# Personalized Recommendation System

## Overview
This project builds a **personalized recommendation engine** using both Collaborative Filtering (matrix factorization)
and Content-Based Filtering (genre similarity). It's designed to work with the MovieLens 100k dataset (or larger MovieLens releases).
The repository contains scripts to download the dataset, preprocess it, train a hybrid recommender, and serve recommendations.

## Quick start
1. Create a Python virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate   # or .\venv\Scripts\activate on Windows PowerShell
   pip install -r requirements.txt
   ```
2. Download MovieLens 100k and preprocess:
   ```bash
   python src/preprocess.py --download
   ```
3. Train models:
   ```bash
   python -m src.train_model --ratings data/ratings.csv --movies data/movies.csv --output_dir models
   ```
4. Get recommendations for a user (example user id 1):
   ```bash
   python -m src.recommend --user_id 1 --top_n 10 --models_dir models --movies data/movies.csv
   ```

## Project Structure
- `data/` -> dataset (scripts will download and create CSVs)
- `src/` -> Python scripts (preprocess, train, recommend)
- `models/` -> saved models and artifacts
- `notebooks/` -> optional notebooks
- `requirements.txt` -> dependencies

## Notes
- By default the scripts target MovieLens 100k (ml-100k). The preprocess script downloads and extracts it.
- Collaborative Filtering uses TruncatedSVD on the user-item sparse matrix to get latent factors.
- Content-based uses movie genres vectors and cosine similarity.
- The final recommender is a weighted hybrid of CF and Content scores (configurable).
