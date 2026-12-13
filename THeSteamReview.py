
import requests
import pandas as pd
import json
import time
import os


APP_ID = 1903340  # Expedition 33 API
# APP_ID = 2357570  # Overwatch APi
# APP_ID = 246090  # Spacebase DF 9 API
# Just un comment what game we needed
TARGET_REVIEWS = 2000

# The review will be considered helpful if has minimum of 1 helpful votes
HELPFUL_THRESHOLD = 1

URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"

PROGRESS_FILE = "steam_expedition33_progress_v2.csv"
CHECKPOINT_FILE = "steam_expedition33_checkpoint_v2.json"
OUTPUT_FILE = "steam_expedition33_review.csv"

# PROGRESS_FILE = "steam_overwatch_progress_v2.csv"
# CHECKPOINT_FILE = "steam_overwatch_checkpoint_v2.json"
# OUTPUT_FILE = "steam_overwatch_review.csv"

# PROGRESS_FILE = "steam_spacebase_df9_progress_v2.csv"
# CHECKPOINT_FILE = "steam_spacebase_df9_checkpoint_v2.json"
# OUTPUT_FILE = "steam_spacebase_df9_review.csv"


reviews_data = []
review_ids = set()
cursor = "*"

if os.path.exists(PROGRESS_FILE):

    old_df = pd.read_csv(PROGRESS_FILE)

    for _, row in old_df.iterrows():

        review_id = str(row["recommendationid"])

        if review_id not in review_ids:

            review_ids.add(review_id)

            reviews_data.append({
                "recommendationid": review_id,
                "review": row["review"],
                "voted_up": bool(row["voted_up"]),
                "helpful_votes": int(row["helpful_votes"]),
                "playtime_at_review": int(row["playtime_at_review"])
            })

    print("Previous progress loaded:", len(reviews_data))

if os.path.exists(CHECKPOINT_FILE):

    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as file:
        checkpoint = json.load(file)

    cursor = checkpoint.get("cursor", "*")

print("Starting Steam review collection...")
print("Target:", TARGET_REVIEWS)
print("Already collected:", len(reviews_data))
print()


# Save each progress
def save_progress(next_cursor):

    progress_df = pd.DataFrame(reviews_data)

    progress_df.to_csv(
        PROGRESS_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as file:
        json.dump({"cursor": next_cursor}, file)


# Collect9ing the reviews
session = requests.Session()

while len(reviews_data) < TARGET_REVIEWS:

    input_data = {
        "appid": APP_ID,
        "filter": 1,
        "languages": ["english"],
        "review_type": 0,
        "purchase_type": 1,
        "num_per_page": 100,
        "cursor": cursor
    }

    params = {
        "input_json": json.dumps(input_data)
    }

    response = None

    # failsafe if the steam review website quota is at limit
    for attempt in range(8):

        try:
            response = session.get(
                URL,
                params=params,
                timeout=30
            )

        except requests.RequestException as error:

            print("Connection error:", error)

            wait_time = min(30 * (2 ** attempt), 300)

            print("Waiting", wait_time, "seconds...")
            time.sleep(wait_time)
            continue

        if response.status_code == 200:
            break

        if response.status_code == 429 or response.status_code >= 500:

            wait_time = min(30 * (2 ** attempt), 300)

            print("Request failed:", response.status_code)
            print("Waiting", wait_time, "seconds...")

            time.sleep(wait_time)
            continue

        print("Unexpected HTTP error:", response.status_code)
        print(response.text[:500])
        break

    else:
        print("Maximum retry attempts reached.")
        print("Saving current progress...")
        break

    if response is None or response.status_code != 200:
        print("Stopping collection.")
        break


# check the response usinng the API
    try:
        data = response.json()
        result = data.get("response", {})

    except ValueError:
        print("Invalid JSON response.")
        break

    reviews = result.get("reviews", [])

    if not reviews:
        print("No more reviews available.")
        break


# Process each reviews 
    for item in reviews:

        review_text = item.get("review", "").strip()
        review_id = item.get("recommendationid")
        voted_up = item.get("voted_up")

        author = item.get("author", {})

        helpful_votes = item.get("votes_up", 0)
        playtime = author.get("playtime_at_review")

        if not review_text:
            continue

        if review_id is None or voted_up is None:
            continue

        if playtime is None:
            continue

        review_id = str(review_id)

        # Check for duplicates
        if review_id in review_ids:
            continue

        review_ids.add(review_id)

        helpful = helpful_votes >= HELPFUL_THRESHOLD

        reviews_data.append({
            "recommendationid": review_id,
            "review": review_text,
            "voted_up": voted_up,
            "helpful_votes": helpful_votes,
            "helpful": helpful,
            "playtime_at_review": playtime
        })

        if len(reviews_data) >= TARGET_REVIEWS:
            break


# Save progress after processing the reviews
    next_cursor = result.get("cursor")

    if not next_cursor or next_cursor == cursor:

        print("No new cursor available.")
        save_progress(cursor)
        break

    cursor = next_cursor

    save_progress(cursor)

    print(
        "Collected:",
        len(reviews_data),
        "/",
        TARGET_REVIEWS
    )

    time.sleep(2)


# Save the data into csv 
save_progress(cursor)

df = pd.DataFrame(reviews_data)

# We want review, recomended, helpful or not, and user playtime
df = df[
    [
        "review",
        "voted_up",
        "helpful",
        "playtime_at_review"
    ]
]

df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print()
print("==========================================")
print("COLLECTION FINISHED")
print("==========================================")

print("Total reviews:", len(df))
print("Saved file:", OUTPUT_FILE)
print("Columns:", df.columns.tolist())

print()
print("Recommendation distribution:")
print(df["voted_up"].value_counts())

print()
print("Helpful distribution:")
print(df["helpful"].value_counts())

print()
print("Playtime statistics (minutes):")
print(df["playtime_at_review"].describe())

print()
print("First 5 reviews:")
print(df.head())
