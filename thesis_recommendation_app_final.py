
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import datetime

# -------------------------------------------------
# Page config + style
# -------------------------------------------------
st.set_page_config(
    page_title="AI Recommendation Demo",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2rem;
    max-width: 1300px;
}
.main-title {
    font-size: 2.2rem;
    font-weight: 800;
    margin-bottom: 0.2rem;
}
.subtitle {
    color: #6b7280;
    margin-bottom: 1rem;
}
.card {
    background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
    border: 1px solid #e5e7eb;
    padding: 1rem;
    border-radius: 18px;
    box-shadow: 0 8px 22px rgba(0,0,0,0.05);
    margin-bottom: 1rem;
}
.metric-card {
    background: linear-gradient(135deg, #eff6ff 0%, #ffffff 100%);
    border: 1px solid #dbeafe;
    padding: 0.8rem 1rem;
    border-radius: 16px;
    box-shadow: 0 6px 18px rgba(37,99,235,0.08);
}
.section-title {
    font-size: 1.15rem;
    font-weight: 700;
    margin: 0.3rem 0 0.8rem 0;
}
.small-note {
    color: #6b7280;
    font-size: 0.92rem;
}
.product-name {
    font-size: 1.2rem;
    font-weight: 700;
    margin-bottom: 0.2rem;
}
.badge {
    display: inline-block;
    padding: 0.25rem 0.55rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 0.3rem;
    margin-bottom: 0.3rem;
}
.badge-blue { background: #dbeafe; color: #1d4ed8; }
.badge-green { background: #dcfce7; color: #15803d; }
.badge-purple { background: #ede9fe; color: #7c3aed; }
.badge-orange { background: #ffedd5; color: #c2410c; }
hr {
    margin: 0.6rem 0 1rem 0;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# -------------------------------------------------
# Data
# -------------------------------------------------
@st.cache_data
def load_transactions() -> pd.DataFrame:
    np.random.seed(42)
    n = 450
    categories = ["Clothing", "Electronics", "Home", "Sports", "Beauty"]
    payment_methods = ["Card", "PayPal", "Digital Wallet"]

    product_map = {
        "Clothing": ["Running Shoes", "Winter Jacket", "T-Shirt", "Jeans"],
        "Electronics": ["Wireless Headphones", "Smartwatch", "Keyboard", "Tablet"],
        "Home": ["Coffee Maker", "Air Fryer", "Desk Lamp", "Vacuum Cleaner"],
        "Sports": ["Yoga Mat", "Dumbbell Set", "Fitness Band", "Cycling Gloves"],
        "Beauty": ["Face Serum", "Hair Dryer", "Skin Cleanser", "Body Lotion"],
    }

    customer_ids = np.random.randint(1001, 1061, size=n)
    chosen_categories = np.random.choice(categories, size=n, p=[0.24, 0.26, 0.2, 0.15, 0.15])

    rows = []
    date_index = pd.date_range("2025-01-01", periods=n, freq="12h")
    for i in range(n):
        category = chosen_categories[i]
        rows.append({
            "Customer ID": customer_ids[i],
            "Age": np.random.randint(18, 60),
            "Gender": np.random.choice(["Male", "Female"]),
            "Product Category": category,
            "Product Name": np.random.choice(product_map[category]),
            "Product Price": round(np.random.uniform(12, 520), 2),
            "Quantity": np.random.randint(1, 5),
            "Payment Method": np.random.choice(payment_methods),
            "Purchase Date": date_index[i],
        })

    df = pd.DataFrame(rows)
    df["AOV"] = df["Product Price"] * df["Quantity"]
    df["Purchase Month"] = pd.to_datetime(df["Purchase Date"]).dt.month
    df["Purchase Day"] = pd.to_datetime(df["Purchase Date"]).dt.day
    df["Purchase DayOfWeek"] = pd.to_datetime(df["Purchase Date"]).dt.dayofweek
    df["Hour of Purchase"] = pd.to_datetime(df["Purchase Date"]).dt.hour
    return df


@st.cache_data
def build_product_catalog() -> pd.DataFrame:
    data = [
        {"Product": "Wireless Headphones", "Category": "Electronics", "Rating": 4.5, "Price": 149,
         "Description": "Latest technology gadgets with high performance and immersive audio."},
        {"Product": "Smartwatch", "Category": "Electronics", "Rating": 4.7, "Price": 199,
         "Description": "Wearable technology for health tracking and notifications."},
        {"Product": "Mechanical Keyboard", "Category": "Electronics", "Rating": 4.4, "Price": 109,
         "Description": "Fast and comfortable keyboard for work, gaming and productivity."},
        {"Product": "Running Shoes", "Category": "Clothing", "Rating": 4.2, "Price": 89,
         "Description": "Comfortable footwear for sport and everyday active lifestyle."},
        {"Product": "Winter Jacket", "Category": "Clothing", "Rating": 4.4, "Price": 129,
         "Description": "Fashionable outfit for casual and cold weather wear."},
        {"Product": "Classic T-Shirt", "Category": "Clothing", "Rating": 4.0, "Price": 29,
         "Description": "Simple everyday clothing item with comfortable breathable material."},
        {"Product": "Coffee Maker", "Category": "Home", "Rating": 4.6, "Price": 99,
         "Description": "Home essentials for a comfortable living space and daily coffee."},
        {"Product": "Air Fryer", "Category": "Home", "Rating": 4.8, "Price": 119,
         "Description": "Kitchen appliance for quick and healthy cooking at home."},
        {"Product": "Desk Lamp", "Category": "Home", "Rating": 4.3, "Price": 39,
         "Description": "Modern lighting accessory for study, work and home decoration."},
        {"Product": "Yoga Mat", "Category": "Sports", "Rating": 4.3, "Price": 35,
         "Description": "Fitness equipment for stretching, yoga and home workouts."},
        {"Product": "Dumbbell Set", "Category": "Sports", "Rating": 4.4, "Price": 75,
         "Description": "Strength training set for home gym and exercise routines."},
        {"Product": "Fitness Band", "Category": "Sports", "Rating": 4.1, "Price": 55,
         "Description": "Activity tracker for training performance and health goals."},
        {"Product": "Face Serum", "Category": "Beauty", "Rating": 4.5, "Price": 42,
         "Description": "Skin care product for hydration, glow and daily beauty routine."},
        {"Product": "Hair Dryer", "Category": "Beauty", "Rating": 4.1, "Price": 58,
         "Description": "Beauty device for fast drying and styling with gentle care."},
        {"Product": "Skin Cleanser", "Category": "Beauty", "Rating": 4.3, "Price": 25,
         "Description": "Gentle skincare cleanser for fresh daily facial care."},
    ]
    return pd.DataFrame(data)


# -------------------------------------------------
# Helpers
# -------------------------------------------------
@st.cache_data
def prepare_similarity(df: pd.DataFrame):
    user_item_matrix = df.pivot_table(
        index="Customer ID",
        columns="Product Category",
        values="AOV",
        aggfunc="sum",
        fill_value=0
    )
    user_similarity = cosine_similarity(user_item_matrix)
    user_similarity_df = pd.DataFrame(
        user_similarity,
        index=user_item_matrix.index,
        columns=user_item_matrix.index
    )
    return user_item_matrix, user_similarity_df


@st.cache_data
def build_content_similarity(products: pd.DataFrame):
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(products["Description"])
    sim = cosine_similarity(tfidf_matrix)
    return pd.DataFrame(sim, index=products["Product"], columns=products["Product"])


def user_based_recommendations(customer_id: int, transactions: pd.DataFrame, sim_df: pd.DataFrame, top_n: int = 3):
    if customer_id not in sim_df.index:
        popular = transactions.groupby("Product Category")["AOV"].sum().sort_values(ascending=False)
        return popular.index[:top_n].tolist()

    similar_users = sim_df.loc[customer_id].sort_values(ascending=False).index[1:6]
    recs = (
        transactions[transactions["Customer ID"].isin(similar_users)]
        .groupby("Product Category")["AOV"]
        .sum()
        .sort_values(ascending=False)
    )
    return recs.index[:top_n].tolist()


def content_based_recommendations(selected_product: str, products: pd.DataFrame, sim_df: pd.DataFrame, top_n: int = 4):
    if selected_product not in sim_df.index:
        return products.sort_values(["Rating", "Price"], ascending=[False, True])["Product"].head(top_n).tolist()
    similar = sim_df[selected_product].sort_values(ascending=False).index[1:top_n + 1]
    return list(similar)


def get_feedback_weight(product: str):
    likes = st.session_state.feedback_store.get(product, {}).get("Like", 0)
    dislikes = st.session_state.feedback_store.get(product, {}).get("Dislike", 0)
    return (likes * 0.15) - (dislikes * 0.20)


def hybrid_recommendations(customer_id: int, selected_product: str, transactions: pd.DataFrame,
                           products: pd.DataFrame, user_sim_df: pd.DataFrame, content_sim_df: pd.DataFrame,
                           category_filter: str | None = None, max_price: float | None = None, top_n: int = 6):
    user_cats = user_based_recommendations(customer_id, transactions, user_sim_df, top_n=3)
    content_products = content_based_recommendations(selected_product, products, content_sim_df, top_n=4)

    recommended = products.copy()
    recommended["Collaborative Match"] = recommended["Category"].isin(user_cats).astype(int)
    recommended["Content Match"] = recommended["Product"].isin(content_products).astype(int)
    recommended["Feedback Bonus"] = recommended["Product"].apply(get_feedback_weight)
    recommended["Top Recommendation Score"] = (
        recommended["Collaborative Match"] * 0.9
        + recommended["Content Match"] * 0.9
        + recommended["Rating"] * 0.35
        + recommended["Feedback Bonus"]
    )

    if category_filter and category_filter != "All":
        recommended = recommended[recommended["Category"] == category_filter]
    if max_price is not None:
        recommended = recommended[recommended["Price"] <= max_price]

    return recommended.sort_values("Top Recommendation Score", ascending=False).head(top_n), user_cats, content_products


def calculate_precision_recall(customer_id: int, recs_df: pd.DataFrame, transactions: pd.DataFrame):
    actual_categories = set(
        transactions[transactions["Customer ID"] == customer_id]["Product Category"].tolist()
    )
    recommended_categories = set(recs_df["Category"].tolist())

    if len(recommended_categories) == 0:
        return 0.0, 0.0

    hits = len(actual_categories & recommended_categories)
    precision = hits / len(recommended_categories)
    recall = hits / len(actual_categories) if len(actual_categories) > 0 else 0.0
    return precision, recall


def explain_recommendation(row, selected_product, user_cats, content_products):
    reasons = []
    if row["Category"] in user_cats:
        reasons.append("matches categories preferred by similar users")
    if row["Product"] in content_products:
        reasons.append(f"is similar to the selected product: {selected_product}")
    if row["Rating"] >= 4.5:
        reasons.append("has a high product rating")
    if row["Price"] <= 60:
        reasons.append("has an affordable price point")
    if not reasons:
        reasons.append("balances product quality and recommendation score")
    return reasons


# -------------------------------------------------
# Feedback
# -------------------------------------------------
if "feedback_log" not in st.session_state:
    st.session_state.feedback_log = []

if "feedback_store" not in st.session_state:
    st.session_state.feedback_store = {}

def save_feedback(customer_id: int, product: str, action: str):
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.feedback_log.append({
        "timestamp": now_str,
        "customer_id": customer_id,
        "product": product,
        "action": action
    })

    if product not in st.session_state.feedback_store:
        st.session_state.feedback_store[product] = {"Like": 0, "Dislike": 0}
    st.session_state.feedback_store[product][action] += 1


# -------------------------------------------------
# Main data prep
# -------------------------------------------------
transactions = load_transactions()
products = build_product_catalog()
user_item_matrix, user_similarity_df = prepare_similarity(transactions)
content_similarity_df = build_content_similarity(products)

customer_ids = sorted(transactions["Customer ID"].unique().tolist())

# -------------------------------------------------
# Header
# -------------------------------------------------
st.markdown('<div class="main-title">🛍️ AI-Driven Personalized Recommendations</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Final user-friendly prototype based on the thesis: hybrid recommendations, explainability, evaluation metrics, customer profiling, trends, and feedback loop.</div>',
    unsafe_allow_html=True
)

# -------------------------------------------------
# Sidebar
# -------------------------------------------------
with st.sidebar:
    st.header("Control Panel")
    selected_customer = st.selectbox("Customer ID", customer_ids, index=0)
    selected_product = st.selectbox("Reference product", products["Product"].tolist(), index=0)
    category_filter = st.selectbox("Category filter", ["All"] + sorted(products["Category"].unique().tolist()))
    max_price = st.slider("Maximum price", min_value=20, max_value=250, value=180, step=10)
    view_mode = st.radio("Layout", ["Grid View", "List View"], index=0)
    top_n = st.slider("Number of recommendations", min_value=3, max_value=8, value=6)

# -------------------------------------------------
# Customer profile
# -------------------------------------------------
customer_data = transactions[transactions["Customer ID"] == selected_customer]

top_category = customer_data["Product Category"].mode().iat[0] if not customer_data.empty else "N/A"
avg_age = customer_data["Age"].mean() if not customer_data.empty else 0
avg_aov = customer_data["AOV"].mean() if not customer_data.empty else 0
fav_payment = customer_data["Payment Method"].mode().iat[0] if not customer_data.empty else "N/A"

left, mid, right = st.columns([1.35, 1.35, 1.3])
with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">👤 Customer Profile</div>', unsafe_allow_html=True)
    st.write(f"**Customer ID:** {selected_customer}")
    st.write(f"**Average age:** {avg_age:.0f}")
    st.write(f"**Favorite category:** {top_category}")
    st.write(f"**Preferred payment method:** {fav_payment}")
    st.write(f"**Average order value:** ${avg_aov:.2f}")
    st.markdown('<div class="small-note">This profile helps explain why specific products are recommended.</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with mid:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📈 Purchase Behavior</div>', unsafe_allow_html=True)
    daily = customer_data.groupby("Purchase Day")["AOV"].mean().reset_index()
    if not daily.empty:
        st.line_chart(daily.set_index("Purchase Day"))
    else:
        st.info("No customer history found.")
    st.markdown('<div class="small-note">Shows average order value over time for the selected customer.</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🔥 Trending Categories</div>', unsafe_allow_html=True)
    trending = transactions.groupby("Product Category")["AOV"].sum().sort_values(ascending=False)
    st.bar_chart(trending)
    st.markdown('<div class="small-note">Helps compare personalized suggestions with overall popularity.</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------------------------
# Recommendations
# -------------------------------------------------
recs, user_cats, content_products = hybrid_recommendations(
    customer_id=selected_customer,
    selected_product=selected_product,
    transactions=transactions,
    products=products,
    user_sim_df=user_similarity_df,
    content_sim_df=content_similarity_df,
    category_filter=category_filter,
    max_price=max_price,
    top_n=top_n
)

precision, recall = calculate_precision_recall(selected_customer, recs, transactions)
top_score = recs["Top Recommendation Score"].max() if not recs.empty else 0.0

m1, m2, m3 = st.columns(3)
with m1:
    st.metric("Precision@K", f"{precision:.2f}")
with m2:
    st.metric("Recall@K", f"{recall:.2f}")
with m3:
    st.metric("Top Recommendation Score", f"{top_score:.2f}")

st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">🎯 Recommended Products</div>', unsafe_allow_html=True)

if recs.empty:
    st.warning("No recommendations found for the selected filters.")
else:
    if view_mode == "Grid View":
        cols = st.columns(2)
        for idx, (_, row) in enumerate(recs.iterrows()):
            reasons = explain_recommendation(row, selected_product, user_cats, content_products)
            with cols[idx % 2]:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown(f'<div class="product-name">{row["Product"]}</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<span class="badge badge-blue">{row["Category"]}</span>'
                    f'<span class="badge badge-green">⭐ {row["Rating"]}</span>'
                    f'<span class="badge badge-purple">${row["Price"]}</span>'
                    f'<span class="badge badge-orange">Score {row["Top Recommendation Score"]:.2f}</span>',
                    unsafe_allow_html=True
                )
                st.caption(row["Description"])
                st.write("**Why this recommendation?**")
                for r in reasons:
                    st.write(f"- This product {r}.")
                c1, c2 = st.columns(2)
                with c1:
                    if st.button(f"👍 Like", key=f"like_{row['Product']}"):
                        save_feedback(selected_customer, row["Product"], "Like")
                        st.success(f"You liked {row['Product']}")
                with c2:
                    if st.button(f"👎 Dislike", key=f"dislike_{row['Product']}"):
                        save_feedback(selected_customer, row["Product"], "Dislike")
                        st.warning(f"You disliked {row['Product']}")
                st.markdown('</div>', unsafe_allow_html=True)
    else:
        for _, row in recs.iterrows():
            reasons = explain_recommendation(row, selected_product, user_cats, content_products)
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown(f'<div class="product-name">{row["Product"]}</div>', unsafe_allow_html=True)
            st.write(f"**Category:** {row['Category']}  |  **Rating:** {row['Rating']}  |  **Price:** ${row['Price']}  |  **Score:** {row['Top Recommendation Score']:.2f}")
            st.caption(row["Description"])
            st.write("**Why this recommendation?**")
            for r in reasons:
                st.write(f"- This product {r}.")
            c1, c2 = st.columns(2)
            with c1:
                if st.button(f"👍 Like {row['Product']}", key=f"like_list_{row['Product']}"):
                    save_feedback(selected_customer, row["Product"], "Like")
                    st.success(f"You liked {row['Product']}")
            with c2:
                if st.button(f"👎 Dislike {row['Product']}", key=f"dislike_list_{row['Product']}"):
                    save_feedback(selected_customer, row["Product"], "Dislike")
                    st.warning(f"You disliked {row['Product']}")
            st.markdown('</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# -------------------------------------------------
# Model logic and feedback section
# -------------------------------------------------
c_logic, c_feedback = st.columns([1.1, 0.9])

with c_logic:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🧠 Model Logic</div>', unsafe_allow_html=True)
    st.markdown(
        "- **Collaborative filtering:** identifies categories preferred by similar users.\n"
        "- **Content-based filtering:** compares product descriptions and similarity.\n"
        "- **Hybrid model:** combines both signals with product rating.\n"
        "- **Feedback bonus:** likes increase score, dislikes reduce score.\n"
        "- **Explainability block:** shows why every item appears in recommendations."
    )
    st.markdown('</div>', unsafe_allow_html=True)

with c_feedback:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📝 Feedback Summary</div>', unsafe_allow_html=True)
    if st.session_state.feedback_log:
        log_df = pd.DataFrame(st.session_state.feedback_log)
        summary = log_df["action"].value_counts().rename_axis("action").reset_index(name="count")
        st.dataframe(log_df.tail(10), use_container_width=True, height=260)
        st.bar_chart(summary.set_index("action"))
    else:
        st.info("No feedback recorded yet.")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">▶️ Run locally</div>', unsafe_allow_html=True)
st.code("python -m streamlit run thesis_recommendation_app_final.py", language="bash")
st.markdown('</div>', unsafe_allow_html=True)
