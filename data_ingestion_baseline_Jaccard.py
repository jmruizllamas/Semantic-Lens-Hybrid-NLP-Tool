import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import time
import os

# --- 1. CONFIGURATION ---
# Path to the manually downloaded file
DATA_FILE_PATH = os.path.join("data", "bitext_dataset.csv")

SAMPLE_SIZE = 1000  # Number of examples to use for the TEST set
REFERENCE_SIZE = 2000  # Number of examples to keep in MEMORY (Knowledge Base)


# --- 2. DATA LOADING (LOCAL) ---
def load_and_prepare_data():
    print(f"[INFO] Looking for local dataset at: {DATA_FILE_PATH}")

    if not os.path.exists(DATA_FILE_PATH):
        print(f"[ERROR] File not found at {DATA_FILE_PATH}")
        print("Please ensure you created the 'data' folder and renamed the CSV file to 'bitext_dataset.csv'")
        return None

    try:
        # Load the CSV directly
        df = pd.read_csv(DATA_FILE_PATH)

        # Verify columns exist
        required_cols = ['instruction', 'intent']
        if not all(col in df.columns for col in required_cols):
            print(f"[ERROR] The CSV is missing required columns. Found: {df.columns}")
            return None

        # Select only what we need
        df = df[['instruction', 'intent']]

        print(f"[INFO] Dataset loaded successfully. Total rows: {len(df)}")
        print(f"[INFO] Unique Intents found: {df['intent'].nunique()}")

        return df
    except Exception as e:
        print(f"[ERROR] Could not read CSV file.\n{e}")
        return None


# --- 3. PREPROCESSING ---
def preprocess_text(text):
    """
    Tokenizes and removes stopwords.
    """
    text = str(text).lower()

    # Check for NLTK resources and download if missing (safe check)
    try:
        tokens = word_tokenize(text)
    except LookupError:
        print("[INFO] Downloading NLTK 'punkt'...")
        nltk.download('punkt', quiet=True)
        tokens = word_tokenize(text)

    try:
        stop_words = set(stopwords.words('english'))
    except LookupError:
        print("[INFO] Downloading NLTK 'stopwords'...")
        nltk.download('stopwords', quiet=True)
        stop_words = set(stopwords.words('english'))

    # Keep alphanumeric tokens only and remove stopwords
    return [t for t in tokens if t.isalnum() and t not in stop_words]


# --- 4. SIMILARITY MEASURE (JACCARD) ---
def jaccard_similarity(query_tokens, reference_tokens):
    """
    Intersection over Union.
    Returns a score between 0.0 and 1.0.
    """
    set_q = set(query_tokens)
    set_r = set(reference_tokens)

    intersection = len(set_q.intersection(set_r))
    union = len(set_q.union(set_r))

    if union == 0:
        return 0.0
    return intersection / union


# --- 5. THE CLASSIFIER (1-Nearest Neighbor) ---
def predict_intent_jaccard(query_tokens, reference_data):
    """
    Compares the query against ALL reference sentences.
    Returns the INTENT of the sentence with the highest Jaccard score.
    """
    best_score = -1
    best_intent = "unknown"

    # Iterate through our "Knowledge Base" (Reference Data)
    for _, row in reference_data.iterrows():
        ref_tokens = row['tokens']
        score = jaccard_similarity(query_tokens, ref_tokens)

        if score > best_score:
            best_score = score
            best_intent = row['intent']

            # Optimization: If exact match (1.0), stop searching immediately
            if score == 1.0:
                break

    return best_intent, best_score


# --- 6. MAIN PIPELINE ---
def run_pipeline():
    print("--- NLP TOOL: INTENT DETECTION VIA SIMILARITY (MILESTONE 1 - LOCAL) ---")

    # 1. Load Data
    df = load_and_prepare_data()
    if df is None: return

    # 2. Preprocessing
    print("[INFO] Preprocessing text (Tokenization & Stopwords)...")
    # Pre-calculate tokens to save time during comparison
    df['tokens'] = df['instruction'].apply(preprocess_text)

    # 3. Split Data
    print(f"[INFO] Splitting data. Reference Size: {REFERENCE_SIZE}, Test Size: {SAMPLE_SIZE}")

    # We use a stratified split to ensure all intents are represented
    # If the dataset is smaller than REF + SAMPLE, we adjust automatically
    total_needed = REFERENCE_SIZE + SAMPLE_SIZE
    if len(df) < total_needed:
        print(f"[WARN] Dataset smaller than requested split. Using 70% Train, 30% Test.")
        train_df, test_df = train_test_split(df, test_size=0.3, stratify=df['intent'], random_state=42)
    else:
        train_df, test_df = train_test_split(
            df,
            train_size=REFERENCE_SIZE,
            test_size=SAMPLE_SIZE,
            stratify=df['intent'],
            random_state=42
        )

    # 4. Evaluation Loop
    print(f"[INFO] Starting evaluation on {len(test_df)} test queries...")

    predictions = []
    actuals = test_df['intent'].tolist()

    start_time = time.time()

    for i, (_, row) in enumerate(test_df.iterrows()):
        query_tokens = row['tokens']
        predicted_intent, score = predict_intent_jaccard(query_tokens, train_df)
        predictions.append(predicted_intent)

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(test_df)} queries...")

    elapsed = time.time() - start_time
    print(f"[INFO] Prediction finished in {elapsed:.2f} seconds.")

    # 5. Metrics
    accuracy = accuracy_score(actuals, predictions)
    print("\n" + "=" * 30)
    print(f"BASELINE RESULTS (Jaccard 1-NN)")
    print("=" * 30)
    print(f"Accuracy: {accuracy:.4f}")
    print("-" * 30)

    # Show detailed report for top intents
    print("\n[Classification Report (Top Categories)]")
    unique_labels = sorted(list(set(actuals)))
    # We create a safe list of labels that actually appear in the test set to avoid errors
    print(classification_report(actuals, predictions, labels=unique_labels[:10], zero_division=0))

    # 6. Live Examples
    print("\n[Analysis of Examples]")
    examples = test_df.sample(3)
    for _, row in examples.iterrows():
        q_tokens = row['tokens']
        pred, score = predict_intent_jaccard(q_tokens, train_df)
        print(f"Query:       '{row['instruction']}'")
        print(f"True Intent: {row['intent']}")
        print(f"Predicted:   {pred} (Jaccard Score: {score:.2f})")
        print("-" * 10)


if __name__ == "__main__":
    run_pipeline()