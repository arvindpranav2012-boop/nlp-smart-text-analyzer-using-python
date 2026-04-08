import re
import time
from collections import Counter

import pandas as pd
import streamlit as st
import nltk
import spacy

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer


# -------------------------------
# NLTK downloads
# -------------------------------
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

# -------------------------------
# Load spaCy model
# -------------------------------
try:
    nlp = spacy.load("en_core_web_sm")
except Exception:
    st.error("spaCy model not found. Run: python -m spacy download en_core_web_sm")
    st.stop()

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
sentiment_analyzer = SentimentIntensityAnalyzer()


# -------------------------------
# Helper functions
# -------------------------------
def clean_text(text):
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_text(text):
    text = text.lower()
    tokens = word_tokenize(text)
    filtered_tokens = []

    for token in tokens:
        if token.isalpha() and token not in stop_words:
            lemma = lemmatizer.lemmatize(token)
            filtered_tokens.append(lemma)

    return filtered_tokens


def get_keywords(tokens, top_n=10):
    freq = Counter(tokens)
    return freq.most_common(top_n)


def sentiment_analysis(text):
    scores = sentiment_analyzer.polarity_scores(text)
    compound = scores["compound"]

    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    return scores, label


def summarize_text(text, num_sentences=3):
    sentences = sent_tokenize(text)

    if len(sentences) <= num_sentences:
        return text

    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    summarizer = LsaSummarizer()

    summary_sentences = summarizer(parser.document, num_sentences)
    summary = " ".join(str(sentence) for sentence in summary_sentences)

    return summary


def pos_tagging(text):
    doc = nlp(text)
    pos_data = []

    for token in doc:
        if not token.is_space:
            pos_data.append({
                "Token": token.text,
                "Lemma": token.lemma_,
                "POS": token.pos_,
                "Tag": token.tag_
            })

    return pd.DataFrame(pos_data)


def ner_extraction(text):
    doc = nlp(text)
    entities = []

    allowed_labels = {
        "PERSON", "NORP", "FAC", "ORG", "GPE", "LOC",
        "PRODUCT", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE",
        "DATE", "TIME", "PERCENT", "MONEY", "QUANTITY",
        "ORDINAL", "CARDINAL"
    }

    for ent in doc.ents:
        if ent.label_ in allowed_labels:
            meaning = spacy.explain(ent.label_)
            entities.append({
                "Entity": ent.text.strip(),
                "Label": ent.label_,
                "Meaning": meaning if meaning else "Standard named entity"
            })

    ner_df = pd.DataFrame(entities)

    if not ner_df.empty:
        ner_df = ner_df.drop_duplicates().reset_index(drop=True)

    return ner_df


# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="NLP Smart Text Analyzer", layout="wide")
st.title("NLP Smart Text Analyzer")
st.subheader("Mini Project for Natural Language Processing")

st.write("""
This application performs:
- Text preprocessing
- POS tagging
- Named Entity Recognition (NER)
- Sentiment analysis
- Extractive summarization
""")

sample_text = """Microsoft announced a new cloud service in Bengaluru yesterday. 
The company said the platform will help startups scale faster using advanced analytics. 
Several industry experts praised the launch, calling it a major step for India’s tech ecosystem."""

text_input = st.text_area("Enter your text here:", height=250, value=sample_text)

summary_sent_count = st.slider("Number of sentences in summary", min_value=1, max_value=5, value=3)

if st.button("Analyze Text"):
    if not text_input.strip():
        st.warning("Please enter some text.")
    else:
        start_time = time.time()

        text = clean_text(text_input)
        tokens = preprocess_text(text)
        keywords = get_keywords(tokens, top_n=10)
        sentiment_scores, sentiment_label = sentiment_analysis(text)
        summary = summarize_text(text, num_sentences=summary_sent_count)
        pos_df = pos_tagging(text)
        ner_df = ner_extraction(text)

        end_time = time.time()
        processing_time = round(end_time - start_time, 4)

        # Basic metrics
        total_words = len(word_tokenize(text))
        total_sentences = len(sent_tokenize(text))
        total_tokens_after_cleaning = len(tokens)
        summary_words = len(word_tokenize(summary))
        compression_ratio = round((summary_words / total_words) * 100, 2) if total_words > 0 else 0

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Words", total_words)
        col2.metric("Sentences", total_sentences)
        col3.metric("Entities Found", len(ner_df))
        col4.metric("Processing Time (s)", processing_time)

        st.markdown("---")

        # Sentiment
        st.subheader("1. Sentiment Analysis")
        st.write(f"**Sentiment Label:** {sentiment_label}")
        st.write(f"**Scores:** {sentiment_scores}")

        # Summary
        st.subheader("2. Extractive Summary")
        st.write(summary)
        st.write(f"**Summary Compression Ratio:** {compression_ratio}% of original text")

        # Keywords
        st.subheader("3. Top Keywords")
        if keywords:
            keyword_df = pd.DataFrame(keywords, columns=["Keyword", "Frequency"])
            st.dataframe(keyword_df, use_container_width=True)
        else:
            st.write("No keywords found.")

        # Preprocessed tokens
        st.subheader("4. Preprocessed Tokens")
        st.write(tokens)

        # POS tags
        st.subheader("5. POS Tagging")
        st.dataframe(pos_df, use_container_width=True)

        # NER
        st.subheader("6. Named Entity Recognition (NER)")
        if not ner_df.empty:
            st.dataframe(ner_df, use_container_width=True)
        else:
            st.write("No named entities found.")

        # Final interpretation
        st.subheader("7. Final Interpretation")
        st.write(f"""
        - The given text contains **{total_words} words** and **{total_sentences} sentences**.
        - The detected sentiment is **{sentiment_label}**.
        - The application identified **{len(ner_df)} named entities**.
        - A concise summary was generated automatically.
        - This project demonstrates multiple NLP techniques in a single workflow.
        """)