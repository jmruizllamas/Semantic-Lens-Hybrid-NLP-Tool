# Semantic Lens: Hybrid Intent Detection Engine
Semantic Lens is an advanced Natural Language Processing (NLP) system designed to classify user intents with high precision and explainability. It implements a Weighted Consensus Architecture, orchestrating four distinct inference engines—ranging from lexical matching to state-of-the-art transformers—to bridge the gap between computational speed and semantic understanding.This project serves as a comprehensive study and implementation of modern NLP techniques applied to intent recognition in customer support scenarios.

## 🚀 Key Features
### Hybrid Architecture: 
Combines four algorithms to balance precision and latency:
Jaccard Similarity: Set-theoretic baseline for exact lexical matches. Fast and interpretable.
TF-IDF Vectorization: Statistical weighting for domain-specific keywords. Excellent for technical jargon.
GloVe Embeddings: Dense vector mapping for synonymy resolution. Captures word analogies.
Sentence-BERT (SBERT): Contextual transformers for complex natural language understanding. Handles ambiguity and syntax.
### Weighted Consensus Logic: 
A voting mechanism that aggregates confidence scores from all engines to produce a robust final verdict.
### Explainable AI (XAI): 
The UI visualizes the decision-making process, showing individual model contributions to the final intent classification.
### Real-time Interface: 
Built with Streamlit for immediate interaction and testing.
## 🛠️ Architecture Overview
The system processes user queries through a pipeline that progressively increases in semantic depth:
| Engine | Type | Role | Latency (CPU) | Accuracy |
|:---|:---|:---|:---|:---|
| **Jaccard** | Lexical | High-speed filter for exact matches. | <1ms | ~88% |
| **TF-IDF** | Statistical | Identifies rare, discriminative keywords. | ~1ms | ~91% |
| **GloVe** | Static Vectors | Handles synonyms and analogies. | ~1.5ms | ~87% |
| **SBERT** | Contextual DL | Understands syntax, negation, and nuance. | ~45ms | ~96.5% |

*(Benchmarks performed on standard CPU infrastructure without GPU acceleration)*

## 📦 Installation
### Prerequisites:
- Python 3.9 or higher
- pip package manager
- Basic understanding of virtual environments

### Setup Steps:
1. **Clone the repository:**

   *git clone [https://github.com/jmruizllamas/Semantic-Lens-Hybrid-NLP-Tool](https://github.com/jmruizllamas/Semantic-Lens-Hybrid-NLP-Tool)*
   
   *cd semantic-lens*

3. **Create a virtual environment (Recommended):**
   
   It is best practice to run this project in a virtual environment to avoid dependency conflicts.
   
*# Windows*

python -m venv venv

.\venv\Scripts\activate

*# macOS/Linux*

python3 -m venv venv

source venv/bin/activate

4. Install dependencies:

pip install -r requirements.txt

5. Download NLTK Data:

The system requires standard stopwords and tokenizers. Run the following command in your terminal or python console:

*python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"*

## 💻 Usage:

To launch the web interface locally:
1. Ensure your dataset (bitext_dataset.csv) is placed inside the data/ directory.
2. Run the Streamlit application: *streamlit run app.py*

The application will open automatically in your default web browser (usually at http://localhost:8501).
### User Interface Guide
1. Sidebar: Adjust the "Strictness Level" (threshold) to control how confident the system needs to be to return an intent.
2. Main Panel: Enter a user query (e.g., "I want to get my money back").
3. Consensus Panel: Expand this section to see the real-time voting scores of Jaccard, TF-IDF, GloVe, and SBERT.

## 📊 Experimental Results:

During the experimental phase, the system demonstrated that Sentence-BERT significantly outperforms lexical baselines in handling ambiguity, achieving an accuracy of 96.5%. However, the hybrid approach allows the system to remain efficient by leveraging lighter models for clearer queries.

### Key Finding: The Negation Problem
A critical analysis revealed that while SBERT excels at context, purely cosine-similarity-based approaches struggle with logical negation (e.g., "I do NOT want to delete my account" vs "Delete my account"). Future work will focus on integrating a classifier head to resolve polarity.(See the docs/ folder for the full technical report and latency analysis charts).
## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

### Developed by Juan Manuel Ruiz Llamas
