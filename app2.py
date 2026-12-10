import re
import time
import json

import numpy as np
import requests
import streamlit as st
import torch

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForSeq2SeqLM, AutoModelForCausalLM, AutoTokenizer

# ============================================================
# STREAMLIT CONFIG
# ============================================================

st.set_page_config(
    page_title="Steam Review Summarizer",
    page_icon="🎮",
    layout="wide"
)

st.title("🎮 Steam Game Review Summarizer")

st.write(
    "Enter a Steam App ID to collect recent English reviews "
    "and compare four summarization methods."
)

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "facebook/bart-large-cnn"
QWEN_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

CONTENT_WEIGHT = 0.70
PLAYTIME_WEIGHT = 0.20
HELPFUL_WEIGHT = 0.10

MAX_CHUNK_TOKENS = 850
QWEN_MAX_CHUNK_TOKENS = 1800
EXTRACTIVE_SENTENCES = 10

# ============================================================
# LOAD BART
# ============================================================

@st.cache_resource
def load_bart_model():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        local_files_only=True
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        local_files_only=True
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


# ============================================================
# LOAD QWEN
# ============================================================

@st.cache_resource
def load_qwen_model():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        QWEN_MODEL_NAME,
        local_files_only=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL_NAME,
        local_files_only=True,
        torch_dtype=(
            torch.float16
            if device.type == "cuda"
            else torch.float32
        )
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


# ============================================================
# COLLECT STEAM REVIEWS
# Same logic as Collect_Review.py
# ============================================================

def fetch_steam_reviews(app_id, review_limit=100):
    url = (
        "https://api.steampowered.com/"
        "IUserReviewsService/GetAppReviews/v1/"
    )

    reviews_data = []
    review_ids = set()
    cursor = "*"

    while len(reviews_data) < review_limit:

        input_data = {
            "appid": int(app_id),
            "cursor": cursor,
            "filter": 1,
            "language": "english",
            "review_type": 0,
            "purchase_type": 1,
            "num_per_page": 100
        }

        params = {
            "input_json": json.dumps(input_data)
        }

        response = requests.get(
            url,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        data = response.json()

        response_data = data.get(
            "response",
            {}
        )

        reviews = response_data.get(
            "reviews",
            []
        )

        if not reviews:
            break

        for review in reviews:

            review_text = review.get(
                "review",
                ""
            ).strip()

            if not review_text:
                continue

            review_id = review.get(
                "recommendationid"
            )

            if review_id in review_ids:
                continue

            review_ids.add(
                review_id
            )

            playtime = review.get(
                "author",
                {}
            ).get(
                "playtime_at_review",
                0
            )

            reviews_data.append({
                "review": review_text,
                "recommended": review.get(
                    "voted_up",
                    False
                ),
                "helpful_or_not": review.get(
                    "votes_up",
                    0
                ),
                "playtime_at_review": playtime
            })

            if len(reviews_data) >= review_limit:
                break

        cursor = response_data.get(
            "cursor"
        )

        if not cursor:
            break

        time.sleep(0.5)

    return reviews_data
# ============================================================
# CLEANING
# ============================================================

def clean_steam_ascii(text):
    if not isinstance(text, str):
        return ""

    # Remove Steam BBCode
    text = re.sub(
        r'\[/?(?:b|i|u|h1|h2|h3|spoiler|url|list|olist|quote|code).*?\]',
        '',
        text,
        flags=re.IGNORECASE
    )

    # Remove Steam ASCII / Unicode art
    text = re.sub(
        r'[\u2800-\u28FF\u2500-\u259F\u25A0-\u25FF]',
        '',
        text
    )

    # Remove decorative strings
    text = re.sub(
        r'[-=_*~+]{4,}',
        ' ',
        text
    )

    # Reduce repeated characters
    text = re.sub(
        r'(.)\1{2,}',
        r'\1\1',
        text
    )

    # Remove non-ASCII characters
    text = re.sub(
        r'[^\x00-\x7F]+',
        '',
        text
    )

    # Collapse excessive newlines and spaces
    text = re.sub(
        r'\n{2,}',
        '\n',
        text
    )

    text = re.sub(
        r' {2,}',
        ' ',
        text
    )

    return text.strip()


def is_meaningful_text(text):
    if len(text) < 5:
        return False

    alphanum_count = sum(
        character.isalnum()
        for character in text
    )

    return (
        alphanum_count / len(text)
    ) > 0.65


def clean_reviews(reviews):
    cleaned_reviews = []
    seen = set()

    for review in reviews:

        cleaned_text = clean_steam_ascii(
            review["review"]
        )

        if not is_meaningful_text(
            cleaned_text
        ):
            continue

        # Prevent duplicate cleaned text
        if cleaned_text in seen:
            continue

        seen.add(cleaned_text)

        cleaned_review = review.copy()
        cleaned_review["review"] = cleaned_text

        cleaned_reviews.append(
            cleaned_review
        )

    return cleaned_reviews


# ============================================================
# NORMALIZATION
# ============================================================

def normalize(values):
    values = np.asarray(
        values,
        dtype=float
    )

    if len(values) == 0:
        return values

    minimum = values.min()
    maximum = values.max()

    if maximum == minimum:
        return np.zeros_like(values)

    return (
        values - minimum
    ) / (
        maximum - minimum
    )


# ============================================================
# REVIEW IMPORTANCE
# ============================================================

def calculate_review_importance(reviews):
    review_texts = [
        review["review"]
        for review in reviews
    ]

    # --------------------------------------------------------
    # 1. Content Representativeness
    # --------------------------------------------------------

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(
        review_texts
    )

    centroid = np.asarray(
        matrix.mean(axis=0)
    )

    content_scores = normalize(
        cosine_similarity(
            matrix,
            centroid
        ).flatten()
    )

    # --------------------------------------------------------
    # 2. Playtime
    # --------------------------------------------------------

    playtimes = np.array([
        review["playtime_at_review"] or 0
        for review in reviews
    ], dtype=float)

    playtime_scores = normalize(
        np.log1p(playtimes)
    )

    # --------------------------------------------------------
    # 3. Helpful Votes
    # --------------------------------------------------------

    helpful_votes = np.array([
        review["helpful_or_not"] or 0
        for review in reviews
    ], dtype=float)

    helpful_scores = normalize(
        np.log1p(helpful_votes)
    )

    
    # Final Importance Score
    # --------------------------------------------------------

    return (
        CONTENT_WEIGHT * content_scores
        +
        PLAYTIME_WEIGHT * playtime_scores
        +
        HELPFUL_WEIGHT * helpful_scores
    )


def attach_importance_scores(reviews):
    scores = calculate_review_importance(
        reviews
    )

    for review, score in zip(
        reviews,
        scores
    ):
        review["importance_score"] = float(
            score
        )

    return reviews


# ============================================================
# METHOD 1
# WEIGHTED TF-IDF EXTRACTIVE
# ============================================================

def split_sentences(text):
    return re.split(
        r"(?<=[.!?])\s+",
        text
    )


def weighted_extractive_summary(
    reviews,
    number_of_sentences=10
):
    sentences = []
    sentence_importance = []
    sentence_recommendation = []

    for review in reviews:

        for sentence in split_sentences(
            review["review"]
        ):
            sentence = sentence.strip()

            if len(sentence.split()) < 5:
                continue

            sentences.append(sentence)

            sentence_importance.append(
                review["importance_score"]
            )

            sentence_recommendation.append(
                review["recommended"]
            )

    if not sentences:
        return ""

    # Sentence-level TF-IDF
    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(
        sentences
    )

    centroid = np.asarray(
        matrix.mean(axis=0)
    )

    sentence_content_scores = normalize(
        cosine_similarity(
            matrix,
            centroid
        ).flatten()
    )

    sentence_importance = np.asarray(
        sentence_importance,
        dtype=float
    )

    # Sentence relevance + review importance
    final_scores = (
        0.70 * sentence_content_scores
        +
        0.30 * sentence_importance
    )

    # --------------------------------------------------------
    # Preserve Recommended / Not Recommended Distribution
    # --------------------------------------------------------

    recommended_ratio = (
        sum(
            review["recommended"]
            for review in reviews
        )
        / len(reviews)
    )

    recommended_target = round(
        number_of_sentences
        * recommended_ratio
    )

    not_recommended_target = (
        number_of_sentences
        - recommended_target
    )

    recommended_indices = [
        i
        for i, value in enumerate(
            sentence_recommendation
        )
        if value
    ]

    not_recommended_indices = [
        i
        for i, value in enumerate(
            sentence_recommendation
        )
        if not value
    ]

    recommended_ranked = sorted(
        recommended_indices,
        key=lambda i: final_scores[i],
        reverse=True
    )

    not_recommended_ranked = sorted(
        not_recommended_indices,
        key=lambda i: final_scores[i],
        reverse=True
    )

    selected_indices = (
        recommended_ranked[
            :recommended_target
        ]
        +
        not_recommended_ranked[
            :not_recommended_target
        ]
    )

    selected_indices = sorted(
        selected_indices
    )

    return " ".join(
        sentences[i]
        for i in selected_indices
    )


# ============================================================
# BART CHUNKING
# ============================================================

def create_chunks(
    texts,
    tokenizer,
    max_tokens=MAX_CHUNK_TOKENS
):
    chunks = []
    current = []
    token_count = 0

    for text in texts:

        tokens = tokenizer.encode(
            text,
            add_special_tokens=False
        )

        # One review itself exceeds 850 tokens
        if len(tokens) > max_tokens:

            if current:
                chunks.append(
                    " ".join(current)
                )

                current = []
                token_count = 0

            for start in range(
                0,
                len(tokens),
                max_tokens
            ):
                token_slice = tokens[
                    start:
                    start + max_tokens
                ]

                chunks.append(
                    tokenizer.decode(
                        token_slice,
                        skip_special_tokens=True
                    )
                )

            continue

        # Current chunk would exceed 850 tokens
        if (
            token_count + len(tokens)
            > max_tokens
        ):
            if current:
                chunks.append(
                    " ".join(current)
                )

            current = [text]
            token_count = len(tokens)

        else:
            current.append(text)
            token_count += len(tokens)

    if current:
        chunks.append(
            " ".join(current)
        )

    return chunks


# ============================================================
# BART SUMMARIZATION
# ============================================================

def summarize_chunk(
    text,
    tokenizer,
    model,
    device
):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=1024,
        truncation=True
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        output = model.generate(
            **inputs,
            max_length=300,
            min_length=40,
            num_beams=4,
            length_penalty=2.0,
            early_stopping=True
        )

    return tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )


def hierarchical_bart_summary(
    texts,
    tokenizer,
    model,
    device,
    label,
    progress_callback=None
):
    current_texts = texts
    level = 1

    while True:

        chunks = create_chunks(
            current_texts,
            tokenizer
        )

        summaries = []

        for index, chunk in enumerate(
            chunks,
            start=1
        ):
            if progress_callback:

                progress_callback(
                    label,
                    level,
                    index,
                    len(chunks)
                )

            summaries.append(
                summarize_chunk(
                    chunk,
                    tokenizer,
                    model,
                    device
                )
            )

        if len(summaries) == 1:
            return summaries[0]

        current_texts = summaries
        level += 1


# ============================================================
# METHOD 2
# WEIGHTED FULL BART
# ============================================================

def weighted_full_bart(
    reviews,
    tokenizer,
    model,
    device,
    progress_callback=None
):
    # All reviews are retained.
    # More important reviews are processed first.

    ranked_reviews = sorted(
        reviews,
        key=lambda review:
            review["importance_score"],
        reverse=True
    )

    texts = [
        review["review"]
        for review in ranked_reviews
    ]

    return hierarchical_bart_summary(
        texts,
        tokenizer,
        model,
        device,
        label="Weighted Full BART",
        progress_callback=progress_callback
    )


# ============================================================
# METHOD 3
# WEIGHTED TF-IDF + BART
# ============================================================

def select_weighted_representative_reviews(
    reviews,
    top_n
):
    if len(reviews) <= top_n:
        return reviews

    recommended_reviews = [
        review
        for review in reviews
        if review["recommended"]
    ]

    not_recommended_reviews = [
        review
        for review in reviews
        if not review["recommended"]
    ]

    recommended_ratio = (
        len(recommended_reviews)
        / len(reviews)
    )

    recommended_target = round(
        top_n * recommended_ratio
    )

    not_recommended_target = (
        top_n - recommended_target
    )

    recommended_reviews = sorted(
        recommended_reviews,
        key=lambda review:
            review["importance_score"],
        reverse=True
    )

    not_recommended_reviews = sorted(
        not_recommended_reviews,
        key=lambda review:
            review["importance_score"],
        reverse=True
    )

    selected = (
        recommended_reviews[:recommended_target]
        +
        not_recommended_reviews[:not_recommended_target]
    )

    return selected


def weighted_tfidf_bart(
    reviews,
    tokenizer,
    model,
    device,
    representative_count,
    progress_callback=None
):
    selected_reviews = (
        select_weighted_representative_reviews(
            reviews,
            top_n=representative_count
        )
    )

    selected_reviews = sorted(
        selected_reviews,
        key=lambda review:
            review["importance_score"],
        reverse=True
    )

    texts = [
        review["review"]
        for review in selected_reviews
    ]

    summary = hierarchical_bart_summary(
        texts,
        tokenizer,
        model,
        device,
        label="Weighted TF-IDF + BART",
        progress_callback=progress_callback
    )

    return summary, selected_reviews


# ============================================================
# METHOD 4
# WEIGHTED QWEN
# ============================================================

def create_qwen_chunks(
    texts,
    tokenizer,
    max_tokens=QWEN_MAX_CHUNK_TOKENS
):
    chunks = []
    current = []
    token_count = 0

    for text in texts:
        tokens = tokenizer.encode(
            text,
            add_special_tokens=False
        )

        if len(tokens) > max_tokens:
            if current:
                chunks.append(" ".join(current))
                current = []
                token_count = 0

            for start in range(0, len(tokens), max_tokens):
                token_slice = tokens[start:start + max_tokens]
                chunks.append(
                    tokenizer.decode(
                        token_slice,
                        skip_special_tokens=True
                    )
                )
            continue

        if token_count + len(tokens) > max_tokens:
            if current:
                chunks.append(" ".join(current))
            current = [text]
            token_count = len(tokens)
        else:
            current.append(text)
            token_count += len(tokens)

    if current:
        chunks.append(" ".join(current))

    return chunks


def summarize_qwen_chunk(
    text,
    tokenizer,
    model,
    device
):
    messages = [
        {
            "role": "system",
            "content": (
                "You summarize Steam game reviews. "
                "Create a concise and balanced summary based only on the reviews."
            )
        },
        {
            "role": "user",
            "content": (
                "Summarize the following reviews. Mention the most common "
                "strengths, weaknesses, and overall player opinion.\n\n"
                + text
            )
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = output[0][
        inputs["input_ids"].shape[1]:
    ]

    return tokenizer.decode(
        generated,
        skip_special_tokens=True
    ).strip()


def hierarchical_qwen_summary(
    texts,
    tokenizer,
    model,
    device,
    label="Weighted Qwen",
    progress_callback=None
):
    current_texts = texts
    level = 1

    while True:
        chunks = create_qwen_chunks(
            current_texts,
            tokenizer
        )

        summaries = []

        for index, chunk in enumerate(
            chunks,
            start=1
        ):
            if progress_callback:
                progress_callback(
                    label,
                    level,
                    index,
                    len(chunks)
                )

            summaries.append(
                summarize_qwen_chunk(
                    chunk,
                    tokenizer,
                    model,
                    device
                )
            )

        if len(summaries) == 1:
            return summaries[0]

        current_texts = summaries
        level += 1


def weighted_qwen(
    reviews,
    tokenizer,
    model,
    device,
    progress_callback=None
):
    ranked_reviews = sorted(
        reviews,
        key=lambda review:
            review["importance_score"],
        reverse=True
    )

    texts = [
        review["review"]
        for review in ranked_reviews
    ]

    return hierarchical_qwen_summary(
        texts,
        tokenizer,
        model,
        device,
        progress_callback=progress_callback
    )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("Demo Settings")

    review_limit = st.selectbox(
        "Number of reviews",
        [
            50,
            100,
            150,
            200
        ],
        index=1
    )

    st.caption(
        "100 reviews is recommended "
        "for a live demo."
    )

    st.divider()

    st.write("**Review weighting**")

    st.write(
        f"Content Representativeness: "
        f"{CONTENT_WEIGHT:.0%}"
    )

    st.write(
        f"Playtime: "
        f"{PLAYTIME_WEIGHT:.0%}"
    )

    st.write(
        f"Helpful Votes: "
        f"{HELPFUL_WEIGHT:.0%}"
    )


# ============================================================
# USER INPUT
# ============================================================

app_id = st.text_input(
    "Steam App ID",
    value="2357570",
    help=(
        "Example: "
        "Overwatch = 2357570"
    )
)


# ============================================================
# RUN ANALYSIS
# ============================================================

if st.button(
    "Analyze Game",
    type="primary",
    use_container_width=True
):

    if not app_id.strip().isdigit():

        st.error(
            "Please enter a valid "
            "numeric Steam App ID."
        )

        st.stop()

    # --------------------------------------------------------
    # COLLECT REVIEWS
    # --------------------------------------------------------

    try:

        with st.spinner(
            "Collecting reviews from Steam..."
        ):

            reviews = fetch_steam_reviews(
                app_id.strip(),
                review_limit
            )

    except requests.RequestException as error:

        st.error(
            f"Steam review request failed: "
            f"{error}"
        )

        st.stop()

    if not reviews:

        st.error(
            "No reviews were retrieved "
            "for this Steam App ID."
        )

        st.stop()

    raw_count = len(reviews)

    # --------------------------------------------------------
    # CLEAN REVIEWS
    # --------------------------------------------------------

    reviews = clean_reviews(
        reviews
    )

    if not reviews:

        st.error(
            "No reviews remained "
            "after cleaning."
        )

        st.stop()

    cleaned_count = len(reviews)

    # --------------------------------------------------------
    # CALCULATE IMPORTANCE
    # --------------------------------------------------------

    reviews = attach_importance_scores(
        reviews
    )

    recommended_count = sum(
        review["recommended"]
        for review in reviews
    )

    not_recommended_count = (
        len(reviews)
        - recommended_count
    )

    # Method 3 uses 40% of cleaned reviews
    representative_count = max(
        20,
        round(
            len(reviews) * 0.40
        )
    )

    representative_count = min(
        representative_count,
        len(reviews)
    )

    # --------------------------------------------------------
    # DATASET INFORMATION
    # --------------------------------------------------------

    st.subheader("Dataset")

    col1, col2, col3, col4 = st.columns(
        4
    )

    col1.metric(
        "Collected",
        raw_count
    )

    col2.metric(
        "After Cleaning",
        cleaned_count
    )

    col3.metric(
        "Recommended",
        recommended_count
    )

    col4.metric(
        "Not Recommended",
        not_recommended_count
    )

    st.caption(
        f"Weighted TF-IDF + BART will use "
        f"{representative_count} "
        f"representative reviews."
    )

    # --------------------------------------------------------
    # LOAD BART
    # --------------------------------------------------------

    try:

        with st.spinner(
            "Loading cached BART model..."
        ):

            tokenizer, model, device = (
                load_bart_model()
            )

    except OSError:

        st.error(
            "BART was not found in your "
            "local Hugging Face cache. "
            "The app is configured not to "
            "download the model again."
        )

        st.stop()

    st.info(
        f"BART device: {device}"
    )

    try:
        with st.spinner(
            "Loading cached Qwen model..."
        ):
            (
                qwen_tokenizer,
                qwen_model,
                qwen_device
            ) = load_qwen_model()

    except OSError:
        st.error(
            "Qwen was not found in your local Hugging Face cache. "
            "Download the model once before the live demo."
        )
        st.stop()

    st.info(
        f"Qwen device: {qwen_device}"
    )

    # --------------------------------------------------------
    # PROGRESS
    # --------------------------------------------------------

    st.subheader(
        "Running Summarization"
    )

    method1_status = st.empty()
    method2_status = st.empty()
    method3_status = st.empty()
    method4_status = st.empty()
    progress_text = st.empty()

    def progress_callback(
        label,
        level,
        current,
        total
    ):
        progress_text.write(
            f"{label} — "
            f"Level {level}, "
            f"Chunk {current}/{total}"
        )

    # ========================================================
    # METHOD 1
    # ========================================================

    method1_status.info(
        "Method 1/4 — "
        "Weighted TF-IDF..."
    )

    start = time.perf_counter()

    method1_summary = (
        weighted_extractive_summary(
            reviews,
            number_of_sentences=
                EXTRACTIVE_SENTENCES
        )
    )

    method1_time = (
        time.perf_counter()
        - start
    )

    method1_status.success(
        f"Method 1 complete — "
        f"{method1_time:.2f}s"
    )

    # ========================================================
    # METHOD 2
    # ========================================================

    method2_status.info(
        "Method 2/4 — "
        "Weighted Full BART..."
    )

    start = time.perf_counter()

    method2_summary = weighted_full_bart(
        reviews,
        tokenizer,
        model,
        device,
        progress_callback=
            progress_callback
    )

    method2_time = (
        time.perf_counter()
        - start
    )

    method2_status.success(
        f"Method 2 complete — "
        f"{method2_time:.2f}s"
    )

    # ========================================================
    # METHOD 3
    # ========================================================

    method3_status.info(
        "Method 3/4 — "
        "Weighted TF-IDF + BART..."
    )

    start = time.perf_counter()

    (
        method3_summary,
        selected_reviews
    ) = weighted_tfidf_bart(
        reviews,
        tokenizer,
        model,
        device,
        representative_count=
            representative_count,
        progress_callback=
            progress_callback
    )

    method3_time = (
        time.perf_counter()
        - start
    )

    method3_status.success(
        f"Method 3 complete — "
        f"{method3_time:.2f}s"
    )

    # ========================================================
    # METHOD 4
    # ========================================================

    method4_status.info(
        "Method 4/4 — Weighted Qwen..."
    )

    start = time.perf_counter()

    method4_summary = weighted_qwen(
        reviews,
        qwen_tokenizer,
        qwen_model,
        qwen_device,
        progress_callback=progress_callback
    )

    method4_time = (
        time.perf_counter()
        - start
    )

    method4_status.success(
        f"Method 4 complete — "
        f"{method4_time:.2f}s"
    )

    progress_text.empty()

    # ========================================================
    # RESULTS
    # ========================================================

    st.divider()

    st.header(
        "Summarization Results"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Weighted TF-IDF",
        "Weighted Full BART",
        "Weighted TF-IDF + BART",
        "Weighted Qwen"
    ])

    # --------------------------------------------------------
    # TAB 1
    # --------------------------------------------------------

    with tab1:

        st.subheader(
            "Weighted TF-IDF Extractive"
        )

        st.write(
            method1_summary
        )

        st.caption(
            f"Reviews considered: "
            f"{len(reviews)} | "
            f"Runtime: "
            f"{method1_time:.2f}s"
        )

    # --------------------------------------------------------
    # TAB 2
    # --------------------------------------------------------

    with tab2:

        st.subheader(
            "Weighted Full BART"
        )

        st.write(
            method2_summary
        )

        st.caption(
            f"Reviews used: "
            f"{len(reviews)} | "
            f"Runtime: "
            f"{method2_time:.2f}s"
        )

    # --------------------------------------------------------
    # TAB 3
    # --------------------------------------------------------

    with tab3:

        st.subheader(
            "Weighted TF-IDF + BART"
        )

        st.write(
            method3_summary
        )

        st.caption(
            f"Reviews selected: "
            f"{len(selected_reviews)} "
            f"of {len(reviews)} | "
            f"Runtime: "
            f"{method3_time:.2f}s"
        )

    with tab4:

        st.subheader(
            "Weighted Qwen"
        )

        st.write(
            method4_summary
        )

        st.caption(
            f"Reviews used: "
            f"{len(reviews)} | "
            f"Runtime: "
            f"{method4_time:.2f}s"
        )

    # ========================================================
    # RUNTIME COMPARISON
    # ========================================================

    st.divider()

    st.subheader(
        "Runtime Comparison"
    )

    runtime1, runtime2, runtime3, runtime4 = (
        st.columns(4)
    )

    runtime1.metric(
        "Weighted TF-IDF",
        f"{method1_time:.2f}s"
    )

    runtime2.metric(
        "Weighted Full BART",
        f"{method2_time:.2f}s"
    )

    runtime3.metric(
        "TF-IDF + BART",
        f"{method3_time:.2f}s"
    )

    runtime4.metric(
        "Weighted Qwen",
        f"{method4_time:.2f}s"
    )

