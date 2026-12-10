reviews = load_reviews("data/cleaned/reviews.csv")
reviews = attach_importance_scores(reviews)

# Importance =
# 70% Content Relevance
# 20% Playtime
# 10% Helpfulness

# Method 1: Weighted TF-IDF
tfidf_summary = weighted_extractive_summary(
    reviews
)

# Load BART model
MODEL = "facebook/bart-large-cnn"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)

# Method 2: Weighted Full BART
bart_summary = weighted_full_bart(
    reviews
)

# Method 3: Weighted TF-IDF + BART
hybrid_summary, selected_reviews = (
    weighted_tfidf_bart(reviews)
)

# Save results
json.dump(results, output_file)

