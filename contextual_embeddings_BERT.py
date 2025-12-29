import pandas as pd
import numpy as np
import time
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, classification_report
from sentence_transformers import SentenceTransformer

# --- 1. CONFIGURATION ---
DATA_FILE_PATH = os.path.join("data", "bitext_dataset.csv")
SAMPLE_SIZE = 1000
REFERENCE_SIZE = 2000
# "all-MiniLM-L6-v2" is a generic model optimized for Semantic Search performance/speed ratio
MODEL_NAME = "all-MiniLM-L6-v2"


# --- 2. DATA LOADING ---
def load_data():
    if not os.path.exists(DATA_FILE_PATH):
        print(f"[ERROR] Data file not found at {DATA_FILE_PATH}")
        return None
    return pd.read_csv(DATA_FILE_PATH)


# --- 3. MODEL LOADING ---
def load_transformer_model():
    print(f"[INFO] Loading Sentence-Transformer model ({MODEL_NAME})...")
    try:
        model = SentenceTransformer(MODEL_NAME)
        print("[INFO] Model loaded successfully.")
        return model
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return None


# --- 4. MAIN PIPELINE ---
def run_pipeline():
    print(f"--- NLP TOOL: INTENT DETECTION VIA CONTEXTUAL EMBEDDINGS ({MODEL_NAME}) ---")

    # A. Load Resources
    df = load_data()
    if df is None: return

    model = load_transformer_model()
    if model is None: return

    # B. Split Data
    print(f"[INFO] Splitting data. Reference: {REFERENCE_SIZE}, Test: {SAMPLE_SIZE}")
    train_df, test_df = train_test_split(
        df[['instruction', 'intent']],
        train_size=REFERENCE_SIZE,
        test_size=SAMPLE_SIZE,
        stratify=df['intent'],
        random_state=42
    )

    # --- C. VECTORIZATION (Contextual) ---
    print("[INFO] Encoding sentences using SBERT (Contextual Embeddings)...")
    start_vect = time.time()

    # SentenceTransformers handles tokenization and pooling internally optimized for GPU/CPU
    # convert_to_numpy=True ensures we get a standard matrix immediately
    X_train_matrix = model.encode(train_df['instruction'].tolist(), convert_to_numpy=True)
    X_test_matrix = model.encode(test_df['instruction'].tolist(), convert_to_numpy=True)

    print(f"[INFO] Vectorization complete in {time.time() - start_vect:.2f} seconds.")
    print(f"[INFO] Matrix Shape (Reference): {X_train_matrix.shape}")  # Should be (2000, 384)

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
    print(f"MILESTONE 4 RESULTS (SBERT Transformers)")
    print("=" * 30)
    print(f"Accuracy: {accuracy:.4f}")
    print("-" * 30)

    unique_labels = sorted(list(set(actuals)))
    print(classification_report(actuals, predictions, labels=unique_labels[:10], zero_division=0))

    # Comparative Analysis Log
    print("\n[Project Progress Summary]")
    print(f"1. Jaccard (Lexical):      0.8840")
    print(f"2. TF-IDF (Frequency):     0.9190")
    print(f"3. GloVe (Static Dense):   0.8990")
    print(f"4. SBERT (Contextual):     {accuracy:.4f}")

    # Example Check
    print("\n[Semantic Matching Analysis]")
    idx = 0
    print(f"Query: {test_df.iloc[idx]['instruction']}")
    print(f"True: {actuals[idx]} | Pred: {predictions[idx]}")


if __name__ == "__main__":
    run_pipeline()