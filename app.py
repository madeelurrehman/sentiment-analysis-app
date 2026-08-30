import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Page Configuration
st.set_page_config(
    page_title="Enterprise NLP Sentiment Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS
st.markdown("""
<style>
    /* Metric Card Styling */
    div[data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: bold;
    }
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E88E5;
        margin-bottom: 0.5rem;
    }
    .sub-text {
        font-size: 1rem;
        color: #666;
        margin-bottom: 1.5rem;
    }
    .stAlert {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Load Artifacts
@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load('models/vectorizer.pkl')
    model = joblib.load('models/model.pkl')
    return vectorizer, model

vectorizer, model = load_artifacts()

#  Header
st.markdown('<div class="main-header">🤖 Enterprise NLP Sentiment Intelligence</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Classify customer feedback, inspect feature weights, and run high-volume batch analytics.</div>', unsafe_allow_html=True)

# Main Navigation Tabs
tab1, tab2, tab3 = st.tabs(["🎯 Single & File Analysis", "📁 Bulk CSV Batch Pipeline", "🔬 Model Architecture & Metrics"])

# Single text and file analysis

with tab1:
    col_input, col_results = st.columns([1.2, 1])

    with col_input:
        st.subheader("Input Text Source")
        
        # Source Selection
        input_type = st.radio("Choose Input Type:", ["Direct Text", "Upload .TXT File"], horizontal=True)
        
        user_text = ""
        
        if input_type == "Direct Text":
            sample_preset = st.selectbox("Quick Load Presets:", [
                "Custom Input...",
                "An absolute masterpiece! Stunning visuals, brilliant acting, and an incredible soundtrack.",
                "Terrible experience. The app crashes continuously and customer support is unresponsive."
            ])
            
            default_val = "" if sample_preset == "Custom Input..." else sample_preset
            user_text = st.text_area("Enter content to analyze:", value=default_val, height=180, placeholder="Type review here...")
            
        else:
            txt_file = st.file_uploader("Upload a text file (.txt)", type=["txt"])
            if txt_file is not None:
                user_text = txt_file.read().decode("utf-8")
                st.text_area("File Content Preview:", value=user_text, height=150, disabled=True)

        analyze_btn = st.button("Run Prediction", type="primary", use_container_width=True)

    with col_results:
        st.subheader("Inference Breakdown")
        
        if analyze_btn and user_text.strip():
            # Model Inference
            vec_text = vectorizer.transform([user_text])
            prediction = model.predict(vec_text)[0]
            probabilities = model.predict_proba(vec_text)[0]
            
            neg_pct = probabilities[0] * 100
            pos_pct = probabilities[1] * 100

            # Primary Verdict Card
            if prediction == 1:
                st.success(f"### Verdict: POSITIVE 😊\n**Confidence:** {pos_pct:.2f}%")
            else:
                st.error(f"### Verdict: NEGATIVE ☹️\n**Confidence:** {neg_pct:.2f}%")

            # Metric Cards Display
            m_col1, m_col2 = st.columns(2)
            m_col1.metric("Positive Score", f"{pos_pct:.1f}%", delta=f"{pos_pct-50:.1f}% vs Threshold")
            m_col2.metric("Negative Score", f"{neg_pct:.1f}%", delta=f"{neg_pct-50:.1f}% vs Threshold", delta_color="inverse")

            # Probability Breakdown Chart
            st.markdown("#### Score Distribution")
            chart_df = pd.DataFrame({
                'Class': ['Negative', 'Positive'],
                'Probability (%)': [neg_pct, pos_pct]
            }).set_index('Class')
            
            st.bar_chart(chart_df)

            # Feature Explanation (Top Contributing Words)
            feature_names = np.array(vectorizer.get_feature_names_out())
            coefs = model.coef_[0]
            
            # Extract non-zero words in this text
            nonzero_indices = vec_text.nonzero()[1]
            if len(nonzero_indices) > 0:
                word_weights = [(feature_names[i], coefs[i]) for i in nonzero_indices]
                word_weights.sort(key=lambda x: x[1], reverse=True)
                
                st.markdown("#### Key Influential Terms Found:")
                top_pos = [w[0] for w in word_weights if w[1] > 0][:3]
                top_neg = [w[0] for w in word_weights if w[1] < 0][-3:]
                
                exp_col1, exp_col2 = st.columns(2)
                exp_col1.write(f"🟢 **Positive Drivers:** {', '.join(top_pos) if top_pos else 'None'}")
                exp_col2.write(f"🔴 **Negative Drivers:** {', '.join(top_neg) if top_neg else 'None'}")

        elif analyze_btn:
            st.warning("Please provide valid text before analyzing.")


# Bulk csv Batch Pippeline

with tab2:
    st.subheader("Automated Dataset Classification")
    st.write("Upload any structured CSV file containing customer feedback columns.")

    uploaded_csv = st.file_uploader("Upload CSV Dataset", type=["csv"], key="batch_uploader")

    if uploaded_csv:
        batch_df = pd.read_csv(uploaded_csv)
        st.dataframe(batch_df.head(4), use_container_width=True)

        selected_col = st.selectbox("Select Target Text Column:", batch_df.columns)

        if st.button("Process Entire Dataset", type="primary"):
            with st.spinner("Processing NLP Vectorization & Inference..."):
                # Run Vectorization & Prediction
                texts = batch_df[selected_col].astype(str).tolist()
                vec_batch = vectorizer.transform(texts)
                preds = model.predict(vec_batch)
                probs = model.predict_proba(vec_batch)

                # Append results
                batch_df["Predicted_Sentiment"] = ["Positive" if p == 1 else "Negative" for p in preds]
                batch_df["Confidence_Score (%)"] = [round(np.max(pr) * 100, 2) for pr in probs]

            st.success("Batch classification completed!")

            # Analytics Summary Cards
            count_data = batch_df["Predicted_Sentiment"].value_counts()
            total_records = len(batch_df)
            pos_count = count_data.get("Positive", 0)
            neg_count = count_data.get("Negative", 0)

            sum_c1, sum_c2, sum_c3 = st.columns(3)
            sum_c1.metric("Total Rows Processed", total_records)
            sum_c2.metric("Positive Reviews", pos_count, f"{(pos_count/total_records)*100:.1f}%")
            sum_c3.metric("Negative Reviews", neg_count, f"{(neg_count/total_records)*100:.1f}%", delta_color="inverse")

            # Chart Visuals
            st.markdown("#### Sentiment Overview")
            st.bar_chart(count_data)

            # Export Pipeline
            st.markdown("#### Export Results")
            st.dataframe(batch_df, use_container_width=True)
            
            csv_export = batch_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Annotated CSV File",
                data=csv_export,
                file_name="classified_sentiment_export.csv",
                mime="text/csv",
                type="secondary"
            )

# Model Architercture and Metrix

with tab3:
    st.subheader("Model Technical Specifications")
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.markdown("""
        **Pipeline Architecture:**
        - **Dataset:** IMDb 50k Benchmark Reviews
        - **Vectorization:** TF-IDF (10,000 max features, Unigrams + Bigrams)
        - **Classifier:** Logistic Regression (`C=1.0`, `max_iter=1000`)
        - **Serialization:** `joblib` artifacts
        """)

    with col_b:
        st.markdown("""
        **Performance Benchmarks:**
        - **Overall Test Accuracy:** `88.16%`
        - **Precision (Macro):** `0.88`
        - **Recall (Macro):** `0.88`
        - **F1-Score (Macro):** `0.88`
        """)

    st.divider()
    st.info("💡 **Portfolio Note:** This dashboard showcases both real-time individual prediction with term-level weight inspection and scalable bulk batch processing.")