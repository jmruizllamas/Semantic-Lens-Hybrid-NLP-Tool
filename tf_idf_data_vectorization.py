import pandas as pd
import numpy as np
import time
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, classification_report

# --- 1. CONFIGURATION ---
DATA_FILE_PATH = os.path.join("data", "bitext_dataset.csv")
SAMPLE_SIZE = 1000
REFERENCE_SIZE = 2000


# --- 2. DATA LOADING ---
def load_data():
    if not os.path.exists(DATA_FILE_PATH):
        print(f"[ERROR] Data file not found at {DATA_FILE_PATH}")
        return None
    return pd.read_csv(DATA_FILE_PATH)


# --- 3. MAIN PIPELINE ---
def run_pipeline():
    print("--- NLP TOOL: INTENT DETECTION VIA VECTOR SIMILARITY (MILESTONE 2: TF-IDF) ---")

    # A. Load Data
    df = load_data()
    if df is None: return

    # We only need instruction and intent
    df = df[['instruction', 'intent']]

    # B. Split Data (Knowledge Base vs New Queries)
    print(f"[INFO] Splitting data. Reference: {REFERENCE_SIZE}, Test: {SAMPLE_SIZE}")
    train_df, test_df = train_test_split(
        df,
        train_size=REFERENCE_SIZE,
        test_size=SAMPLE_SIZE,
        stratify=df['intent'],
        random_state=42
    )

    # --- C. VECTORIZATION (The Core Upgrade) ---
    print("[INFO] Building TF-IDF Matrix...")
    start_vect = time.time()

    # 1. Initialize Vectorizer
    # stop_words='english' removes common words automatically
    # max_features=5000 limits the vocabulary to the top 5k distinct words
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)

    # 2. Fit on Reference Data (Learn vocabulary) and Transform Reference Data
    # This creates a matrix of size (2000, 5000)
    X_train_tfidf = vectorizer.fit_transform(train_df['instruction'])

    # 3. Transform Test Data (Use learned vocabulary)
    # This creates a matrix of size (1000, 5000)
    X_test_tfidf = vectorizer.transform(test_df['instruction'])

    print(f"[INFO] Vectorization complete in {time.time() - start_vect:.2f} seconds.")
    print(f"[INFO] Matrix Shape (Reference): {X_train_tfidf.shape}")

    # --- D. SIMILARITY CALCULATION (Cosine) ---
    print("[INFO] Calculating Cosine Similarity (Matrix Multiplication)...")
    start_pred = time.time()

    # Instead of a Python loop, we multiply matrices.
    # Result is a (1000, 2000) matrix where [i, j] is the similarity between test query i and ref query j
    similarity_matrix = cosine_similarity(X_test_tfidf, X_train_tfidf)

    # For each test query (row), find the index of the column with the max score
    # argmax(axis=1) returns the index of the best match in the training set
    best_match_indices = similarity_matrix.argmax(axis=1)

    # Retrieve the intents corresponding to those indices
    # We need to reset index of train_df to access by integer position 0..1999
    train_df_reset = train_df.reset_index(drop=True)
    predictions = train_df_reset.iloc[best_match_indices]['intent'].values

    elapsed = time.time() - start_pred
    print(f"[INFO] Prediction/Search finished in {elapsed:.4f} seconds.")  # Note: .4f because it will be fast

    # --- E. METRICS ---
    actuals = test_df['intent'].tolist()
    accuracy = accuracy_score(actuals, predictions)

    print("\n" + "=" * 30)
    print(f"MILESTONE 2 RESULTS (TF-IDF)")
    print("=" * 30)
    print(f"Accuracy: {accuracy:.4f}")
    print("-" * 30)

    unique_labels = sorted(list(set(actuals)))
    print(classification_report(actuals, predictions, labels=unique_labels[:10], zero_division=0))

    # --- F. ANALYSIS OF IMPROVEMENT ---
    print("\n[Speed Comparison]")
    print(f"Previous Method (Approx): ~64.0 seconds")
    print(f"Current Method:           {elapsed:.4f} seconds")

    # Example Check
    print("\n[Example Analysis]")
    # Let's look at the first example in the test set
    idx = 0
    query_text = test_df.iloc[idx]['instruction']
    pred_intent = predictions[idx]
    true_intent = actuals[idx]
    print(f"Query: {query_text}")
    print(f"True: {true_intent} | Pred: {pred_intent}")


if __name__ == "__main__":
    run_pipeline()