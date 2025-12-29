import os
import time
import warnings
import re
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import gensim.downloader as api
from sentence_transformers import SentenceTransformer

# --- CONFIGURATION & SUPPRESSION ---
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore")

DATA_FILE_PATH = os.path.join("data", "bitext_dataset.csv")

# Massive scale for maximum coverage
REFERENCE_SIZE = 20000


class SemanticLensAugmented:
    def __init__(self):
        print(f"\n🔎 INITIALIZING SEMANTIC LENS ENGINE v3.1 (Scale: {REFERENCE_SIZE} refs)...")

        # Slang Map & Semantic Corrections (Inference-time Data Augmentation)
        # We use Regex (\b) to ensure whole word matching
        self.slang_map = {
            r"\bdough\b": "money",
            r"\bbucks\b": "money",
            r"\bcash\b": "money",
            r"\btrash\b": "bad quality",
            r"\brubbish\b": "bad quality",
            r"\bcops\b": "police",
            r"\bflat\b": "shipping address",  # Context aid for moving
            r"\bpad\b": "shipping address",
            r"\bcredential\b": "password",
            r"\blogin\b": "access",
            r"\bbill\b": "invoice",  # Explicitly resolves bill/invoice ambiguity
            r"\bnuke\b": "cancel",
            r"\bkill\b": "cancel",
        }

        self._load_data()
        self._init_models()
        print("✅ SYSTEM READY (Augmented Mode Active).\n")

    def _load_data(self):
        """Loads and prepares the Knowledge Base (KB)."""
        print("   [1/5] Loading Knowledge Base...")
        if not os.path.exists(DATA_FILE_PATH):
            raise FileNotFoundError(f"Critical: Data not found at {DATA_FILE_PATH}")

        full_df = pd.read_csv(DATA_FILE_PATH)

        required_cols = ['instruction', 'intent', 'response']
        if not all(col in full_df.columns for col in required_cols):
            raise ValueError(f"CSV missing required columns: {required_cols}")

        # Stratified loading
        if len(full_df) <= REFERENCE_SIZE:
            self.kb_df = full_df.copy()
            print(f"         > Loaded FULL dataset ({len(self.kb_df)} rows).")
        else:
            self.kb_df, _ = train_test_split(
                full_df[required_cols],
                train_size=REFERENCE_SIZE,
                stratify=full_df['intent'],
                random_state=42
            )
            print(f"         > Loaded {len(self.kb_df)} reference sentences (Subset).")

        self.kb_df = self.kb_df.reset_index(drop=True)
        self.intents = self.kb_df['intent'].values

        # Pre-processing
        self._ensure_nltk()
        self.kb_df['tokens'] = self.kb_df['instruction'].apply(self._preprocess_text)

    def _ensure_nltk(self):
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            nltk.download('stopwords', quiet=True)
            nltk.download('punkt', quiet=True)
            self.stop_words = set(stopwords.words('english'))

    def _preprocess_text(self, text):
        text = str(text).lower()
        tokens = word_tokenize(text)
        return [t for t in tokens if t.isalnum() and t not in self.stop_words]

    def _init_models(self):
        # 1. TF-IDF
        print("   [2/5] Training TF-IDF Engine...")
        self.tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_features=10000)
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.kb_df['instruction'])

        # 2. GloVe
        print("   [3/5] Loading GloVe Embeddings...")
        try:
            self.glove_model = api.load("glove-wiki-gigaword-100")
        except:
            print("         [WARN] GloVe failed. Engine disabled.")
            self.glove_model = None

        if self.glove_model:
            vectors = [self._sentence_to_glove(x) for x in self.kb_df['instruction']]
            self.glove_matrix = np.vstack(vectors)

        # 3. SBERT
        print("   [4/5] Loading SBERT Transformer...")
        self.sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
        print("         > Encoding massive matrix (this may take a few seconds)...")
        self.sbert_matrix = self.sbert_model.encode(
            self.kb_df['instruction'].tolist(),
            convert_to_numpy=True,
            show_progress_bar=True
        )

        print("   [5/5] All Engines Online.")

    def _sentence_to_glove(self, text):
        tokens = self._preprocess_text(text)
        valid = [self.glove_model[t] for t in tokens if t in self.glove_model]
        if not valid: return np.zeros(self.glove_model.vector_size)
        return np.mean(valid, axis=0)

    def _normalize_slang(self, text):
        """
        Injects canonical terms alongside detected slang.
        """
        text_lower = text.lower()
        augmented_text = text_lower

        for pattern, replacement in self.slang_map.items():
            if re.search(pattern, text_lower):
                clean_pattern = pattern.replace(r'\b', '')
                # We append the replacement rather than overwriting to keep context
                augmented_text = re.sub(pattern, f"{clean_pattern} {replacement}", augmented_text)

        return augmented_text

    # --- CORE ANALYSIS ---

    def analyze(self, query, custom_weights=None):
        """
        Analyzes the query using all engines.
        :param custom_weights: Dict with weights (e.g., {'SBERT': 0.5, ...})
        """
        start_time = time.time()

        # 1. Query Normalization / Expansion
        augmented_query = self._normalize_slang(query)
        was_augmented = augmented_query != query.lower()

        results = {}

        # 2. TF-IDF
        q_vec_tfidf = self.tfidf_vectorizer.transform([augmented_query])
        sims_tfidf = cosine_similarity(q_vec_tfidf, self.tfidf_matrix).flatten()
        best_t_idx = sims_tfidf.argmax()
        results['TF-IDF'] = {
            'intent': self.intents[best_t_idx],
            'conf': sims_tfidf[best_t_idx],
            'match': self.kb_df.iloc[best_t_idx]['instruction'],
            'response': self.kb_df.iloc[best_t_idx]['response']
        }

        # 3. GloVe
        if self.glove_model:
            q_vec_glove = self._sentence_to_glove(augmented_query).reshape(1, -1)
            sims_glove = cosine_similarity(q_vec_glove, self.glove_matrix).flatten()
            best_g_idx = sims_glove.argmax()
            results['GloVe'] = {
                'intent': self.intents[best_g_idx],
                'conf': sims_glove[best_g_idx],
                'match': self.kb_df.iloc[best_g_idx]['instruction'],
                'response': self.kb_df.iloc[best_g_idx]['response']
            }
        else:
            results['GloVe'] = {'intent': 'N/A', 'conf': 0.0, 'match': 'N/A', 'response': ''}

        # 4. SBERT
        q_vec_sbert = self.sbert_model.encode([augmented_query])
        sims_sbert = cosine_similarity(q_vec_sbert, self.sbert_matrix).flatten()
        best_s_idx = sims_sbert.argmax()
        results['SBERT'] = {
            'intent': self.intents[best_s_idx],
            'conf': sims_sbert[best_s_idx],
            'match': self.kb_df.iloc[best_s_idx]['instruction'],
            'response': self.kb_df.iloc[best_s_idx]['response']
        }

        # --- CONSENSUS & RESPONSE SELECTION ---
        final_verdict, justification, final_response, confidence_level = self._compute_consensus(results,
                                                                                                 custom_weights)

        if was_augmented:
            justification += f" [NOTE: Query internally expanded to '{augmented_query}' to handle slang]"

        elapsed = time.time() - start_time
        return {
            'query': query,
            'engines': results,
            'verdict': final_verdict,
            'response': final_response,
            'confidence': confidence_level,
            'justification': justification,
            'time': elapsed
        }

    def _compute_consensus(self, res, custom_weights=None):
        # Default Weights (Optimized for Bitext Dataset)
        weights = {'SBERT': 0.55, 'TF-IDF': 0.30, 'GloVe': 0.15}

        # Override if custom weights provided (Dynamic Mode)
        if custom_weights:
            weights = custom_weights

        vote_tally = {}

        for model, data in res.items():
            intent = data['intent']
            if intent == 'N/A': continue

            # Apply weight
            vote_score = weights.get(model, 0.0) * data['conf']
            vote_tally[intent] = vote_tally.get(intent, 0) + vote_score

        if not vote_tally:
            return "UNKNOWN", "No classification possible.", "I didn't understand that.", "LOW"

        winner = max(vote_tally, key=vote_tally.get)

        # Response Strategy: Priority SBERT > TF-IDF > GloVe
        if res['SBERT']['intent'] == winner:
            final_response = res['SBERT']['response']
            primary_conf = res['SBERT']['conf']
            model_name = "SBERT"
        elif res['TF-IDF']['intent'] == winner:
            final_response = res['TF-IDF']['response']
            primary_conf = res['TF-IDF']['conf']
            model_name = "TF-IDF"
        else:
            final_response = res['GloVe']['response']
            primary_conf = res['GloVe']['conf']
            model_name = "GloVe"

        # Safety Threshold
        confidence_level = "HIGH"
        if primary_conf < 0.45:
            confidence_level = "LOW"
            final_response = f"[LOW CONFIDENCE] I think you mean {winner}...\n{final_response}"
            justification = f"Winner is {winner} but confidence ({primary_conf:.2f}) is low."
        else:
            justification = f"Consensus: {winner}. Best match by {model_name} ({primary_conf:.2f})."

        return winner, justification, final_response, confidence_level