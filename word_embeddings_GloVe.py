import pandas as pd
import numpy as np
import time
import os
import gensim.downloader as api
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, classification_report
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# --- 1. CONFIGURATION ---
DATA_FILE_PATH = os.path.join("data", "bitext_dataset.csv")
SAMPLE_SIZE = 1000
REFERENCE_SIZE = 2000
MODEL_NAME = "glove-wiki-gigaword-100"  # 100-dimensional vectors, trained on Wikipedia


# --- 2. DATA LOADING ---
def load_data():
    if not os.path.exists(DATA_FILE_PATH):
        print(f"[ERROR] Data file not found at {DATA_FILE_PATH}")
        return None
    return pd.read_csv(DATA_FILE_PATH)


# --- 3. EMBEDDING LOADER ---
def load_glove_model():
    print(f"[INFO] Loading GloVe model ({MODEL_NAME})... this might take a minute...")
    try:
        # Gensim handles the download and caching automatically
        model = api.load(MODEL_NAME)
        print("[INFO] Model loaded successfully.")
        return model
    except Exception as e:
        print(f"[ERROR] Failed to load Gensim model: {e}")
        return None


# --- 4. SENTENCE VECTORIZATION (MEAN POOLING) ---
def sentence_to_vector(text, model, stop_words):
    """
    Converts a sentence to a vector by averaging the vectors of its words.
    """
    text = str(text).lower()
    try:
        tokens = word_tokenize(text)
    except:
        tokens = text.split()  # Fallback

    # Filter tokens: must be alphanumeric, not a stopword, and EXIST in the GloVe model
    valid_vectors = []
    for t in tokens:
        if t.isalnum() and t not in stop_words and t in model:
            valid_vectors.append(model[t])

    if not valid_vectors:
        # If no words found (e.g. only unknown slang), return a vector of zeros
        return np.zeros(model.vector_size)

    # Calculate the Mean Vector (Centroid of the sentence)
    return np.mean(valid_vectors, axis=0)


# --- 5. MAIN PIPELINE ---
def run_pipeline():
    print(f"--- NLP TOOL: INTENT DETECTION VIA DENSE EMBEDDINGS ({MODEL_NAME}) ---")

    # A. Load Resources
    df = load_data()
    if df is None: return

    glove_model = load_glove_model()
    if glove_model is None: return

    try:
        stop_words = set(stopwords.words('english'))
    except:
        nltk.download('stopwords', quiet=True)
        nltk.download('punkt', quiet=True)
        stop_words = set(stopwords.words('english'))

    # B. Split Data
    print(f"[INFO] Splitting data. Reference: {REFERENCE_SIZE}, Test: {SAMPLE_SIZE}")
    train_df, test_df = train_test_split(
        df[['instruction', 'intent']],
        train_size=REFERENCE_SIZE,
        test_size=SAMPLE_SIZE,
        stratify=df['intent'],
        random_state=42
    )

    # --- C. VECTORIZATION (Dense) ---
    print("[INFO] Vectorizing sentences using GloVe Mean Pooling...")
    start_vect = time.time()

    # Apply transformation row by row
    # Result is a list of numpy arrays
    X_train_list = train_df['instruction'].apply(lambda x: sentence_to_vector(x, glove_model, stop_words)).tolist()
    X_test_list = test_df['instruction'].apply(lambda x: sentence_to_vector(x, glove_model, stop_words)).tolist()

    # Convert list of arrays to a 2D Matrix (N_samples, 100)
    X_train_matrix = np.vstack(X_train_list)
    X_test_matrix = np.vstack(X_test_list)

    print(f"[INFO] Vectorization complete in {time.time() - start_vect:.2f} seconds.")
    print(f"[INFO] Matrix Shape (Reference): {X_train_matrix.shape}")  # Should be (2000, 100)

    # --- D. SIMILARITY & PREDICTION ---
    print("[INFO] Calculating Cosine Similarity...")
    start_pred = time.time()

    # 1. Compute Cosine Similarity Matrix
    similarity_matrix = cosine_similarity(X_test_matrix, X_train_matrix)

    # 2. Find Best Matches
    best_match_indices = similarity_matrix.argmax(axis=1)

    # 3. Retrieve Intents
    train_df_reset = train_df.reset_index(drop=True)
    predictions = train_df_reset.iloc[best_match_indices]['intent'].values

    elapsed = time.time() - start_pred
    print(f"[INFO] Prediction finished in {elapsed:.4f} seconds.")

    # --- E. METRICS ---
    actuals = test_df['intent'].tolist()
    accuracy = accuracy_score(actuals, predictions)

    print("\n" + "=" * 30)
    print(f"MILESTONE 3 RESULTS (GloVe Embeddings)")
    print("=" * 30)
    print(f"Accuracy: {accuracy:.4f}")
    print("-" * 30)

    unique_labels = sorted(list(set(actuals)))
    print(classification_report(actuals, predictions, labels=unique_labels[:10], zero_division=0))

    # Example Check (Semantic check)
    print("\n[Semantic Matching Analysis]")
    # Let's find an example where predictions might differ or be interesting
    idx = 0
    print(f"Query: {test_df.iloc[idx]['instruction']}")
    print(f"True: {actuals[idx]} | Pred: {predictions[idx]}")


if __name__ == "__main__":
    run_pipeline()