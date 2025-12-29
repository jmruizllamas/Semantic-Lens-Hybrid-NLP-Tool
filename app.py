import streamlit as st
import pandas as pd
import altair as alt
import time

# Import the engine
try:
    from semantic_lens_final import SemanticLensAugmented
except ImportError:
    st.error("⚠️ Error: 'semantic_lens_final.py' not found. Please ensure the engine file is in the same directory.")
    st.stop()

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Semantic Lens Research",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .chat-bubble {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
        border-left: 5px solid #ff4b4b;
    }
    .user-query {
        font-weight: bold;
        color: #31333F;
    }
    .bot-response {
        font-style: italic;
        color: #555;
    }
</style>
""", unsafe_allow_html=True)


# --- ENGINE CACHING ---
@st.cache_resource
def load_engine():
    return SemanticLensAugmented()


# --- SIDEBAR (CONTROLS) ---
with st.sidebar:
    st.title("🎛️ Control Lab")
    st.write("Tweaking the Hybrid Engine weights allows to simulate model failures.")

    st.markdown("### ⚖️ Model Weights")

    # Sliders for Dynamic Weighting
    w_sbert = st.slider("SBERT (Contextual)", 0.0, 1.0, 0.55, 0.05, help="Weight for the Sentence Transformer model.")
    w_tfidf = st.slider("TF-IDF (Lexical)", 0.0, 1.0, 0.30, 0.05, help="Weight for the frequency-based model.")
    w_glove = st.slider("GloVe (Static)", 0.0, 1.0, 0.15, 0.05, help="Weight for the Word Embeddings model.")

    # Store in dictionary
    dynamic_weights = {
        'SBERT': w_sbert,
        'TF-IDF': w_tfidf,
        'GloVe': w_glove
    }

    st.info(f"Total Weight: {w_sbert + w_tfidf + w_glove:.2f}")
    if (w_sbert + w_tfidf + w_glove) == 0:
        st.error("Total weight cannot be zero!")

    st.markdown("---")
    st.markdown("### 📚 Dataset Stats")
    st.caption("Bitext Customer Support")
    st.caption("~20,000 Reference Intents")
    st.caption("Slang Injection: **Active**")

# --- MAIN INTERFACE ---

st.title("🔍 Semantic Lens: Hybrid Search Engine")
st.markdown("### A diagnostic tool for analyzing Lexical vs. Semantic overlap in Intent Detection")

# 1. Load Engine
with st.spinner("🚀 Booting up Neural Engines & Loading Knowledge Base..."):
    lens = load_engine()

# 2. User Input
query = st.text_input("Enter a user query:", placeholder="e.g., I want my dough back, the product is trash")

if query:
    # 3. Analyze (With Dynamic Weights)
    analysis = lens.analyze(query, custom_weights=dynamic_weights)

    # --- LAYOUT ---
    col_left, col_right = st.columns([1, 1.2])

    # --- LEFT PANEL: USER EXPERIENCE ---
    with col_left:
        st.subheader("🤖 Chatbot Output")

        # Styled Chat Box
        st.markdown(f"""
        <div class="chat-bubble">
            <div class="user-query">👤 User: "{analysis['query']}"</div>
            <br>
            <div class="bot-response">🤖 Bot: "{analysis['response']}"</div>
        </div>
        """, unsafe_allow_html=True)

        # Technical Verdict
        st.success(f"**Detected Intent:** `{analysis['verdict']}`")

        # Show Data Augmentation (Slang)
        if "internally expanded" in analysis['justification']:
            st.warning("⚡ **Query Expansion Triggered!** Slang/Synonym detected.")
            st.caption(f"Reasoning: {analysis['justification']}")
        else:
            st.info(f"💡 **Reasoning:** {analysis['justification']}")

    # --- RIGHT PANEL: RESEARCH X-RAY ---
    with col_right:
        st.subheader("🩻 Under the Hood (Model Competition)")

        # Prepare Data for Chart
        engines_data = []
        for name, res in analysis['engines'].items():
            if res['intent'] != 'N/A':
                # We also want to visualize the Weighted Vote
                raw_conf = res['conf']
                weighted_score = raw_conf * dynamic_weights.get(name, 0)

                engines_data.append({
                    "Engine": name,
                    "Raw Confidence": raw_conf,
                    "Weighted Contribution": weighted_score,
                    "Vote Intent": res['intent']
                })

        df_chart = pd.DataFrame(engines_data)

        # Altair Bar Chart
        chart = alt.Chart(df_chart).mark_bar().encode(
            x=alt.X('Raw Confidence', scale=alt.Scale(domain=[0, 1]), title="Raw Confidence Score (0-1)"),
            y=alt.Y('Engine', sort='-x', title="NLP Model"),
            color=alt.Color('Vote Intent', legend=alt.Legend(title="Proposed Intent")),
            tooltip=['Engine', 'Raw Confidence', 'Weighted Contribution', 'Vote Intent']
        ).properties(
            height=200
        )

        st.altair_chart(chart, use_container_width=True)

        # Evidence Table
        st.markdown("#### 📄 Semantic Matches (Evidence)")

        evidence_data = []
        for name, res in analysis['engines'].items():
            if res['intent'] != 'N/A':
                evidence_data.append({
                    "Model": name,
                    "Proposed Intent": res['intent'],
                    "Matched Snippet (Training Data)": res['match']
                })

        st.table(pd.DataFrame(evidence_data))

        st.caption(f"Processing Time: {analysis['time']:.4f} seconds")

else:
    # Empty State
    st.markdown("""
    <br>
    <div style="text-align: center; color: #888;">
        <h4>🧪 Experimental Mode Active</h4>
        <p>Use the sliders on the left to simulate different model architectures.</p>
        <p><i>Try setting SBERT to 0.0 and see if TF-IDF can understand "dough" (money).</i></p>
    </div>
    """, unsafe_allow_html=True)