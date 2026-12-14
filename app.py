import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Customer Segmentation")
st.write(
    "Discover customer groups using **K-Means clustering** based on "
    "annual income and spending score."
)

st.sidebar.header("Project settings")
uploaded_file = st.sidebar.file_uploader(
    "Upload Mall_Customers.csv",
    type=["csv"]
)

@st.cache_data
def load_default_data():
    # Fallback dataset is expected beside app.py.
    return pd.read_csv("Mall_Customers.csv")

try:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        data_source = "Uploaded CSV"
    else:
        df = load_default_data()
        data_source = "Mall_Customers.csv"
except FileNotFoundError:
    st.error(
        "Dataset not found. Upload Mall_Customers.csv using the sidebar, "
        "or place it in the same folder as app.py."
    )
    st.stop()
except Exception as error:
    st.error(f"Could not read the CSV file: {error}")
    st.stop()

required_columns = ["Annual Income (k$)", "Spending Score (1-100)"]
missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    st.error(
        "The CSV is missing these required columns: "
        + ", ".join(missing_columns)
    )
    st.stop()

df = df.copy()
for column in required_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.dropna(subset=required_columns).drop_duplicates().copy()

if len(df) < 3:
    st.error("The dataset needs at least 3 valid customer rows.")
    st.stop()

st.caption(f"Data source: {data_source}")

# Dataset overview~~
c1, c2, c3 = st.columns(3)
c1.metric("Customers", f"{len(df):,}")
c2.metric("Features used", "2")
c3.metric("Missing values in selected features", "0")

with st.expander("Preview dataset"):
    st.dataframe(df.head(20), use_container_width=True)

st.subheader("1. Explore the data")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df["Annual Income (k$)"], kde=True, ax=axes[0])
axes[0].set_title("Annual Income Distribution")
sns.histplot(df["Spending Score (1-100)"], kde=True, ax=axes[1])
axes[1].set_title("Spending Score Distribution")
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    ax=ax
)
ax.set_title("Annual Income vs Spending Score")
st.pyplot(fig)
plt.close(fig)

# Clustering controls
st.subheader("2. Configure K-Means clustering")
max_k = min(10, len(df) - 1)
default_k = min(5, max_k)

k = st.sidebar.slider(
    "Number of clusters (K)",
    min_value=2,
    max_value=max_k,
    value=default_k
)

features = ["Annual Income (k$)", "Spending Score (1-100)"]
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow curve and silhouette comparison
wcss = []
silhouette_scores = {}
k_values = range(2, max_k + 1)

for cluster_count in range(1, max_k + 1):
    model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    model.fit(X_scaled)
    wcss.append(model.inertia_)

for cluster_count in k_values:
    model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)
    silhouette_scores[cluster_count] = silhouette_score(X_scaled, labels)

left, right = st.columns(2)

with left:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, max_k + 1), wcss, marker="o")
    ax.set_title("Elbow Method")
    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("WCSS / Inertia")
    ax.set_xticks(range(1, max_k + 1))
    st.pyplot(fig)
    plt.close(fig)

with right:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(
        list(silhouette_scores.keys()),
        list(silhouette_scores.values()),
        marker="o"
    )
    ax.set_title("Silhouette Score")
    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(list(silhouette_scores.keys()))
    st.pyplot(fig)
    plt.close(fig)

# Train selected model
model = KMeans(n_clusters=k, random_state=42, n_init=10)
df["Cluster"] = model.fit_predict(X_scaled)
selected_score = silhouette_score(X_scaled, df["Cluster"])

st.subheader("3. Customer segments")
m1, m2 = st.columns(2)
m1.metric("Selected clusters", k)
m2.metric("Silhouette score", f"{selected_score:.3f}")

fig, ax = plt.subplots(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="tab10",
    s=90,
    ax=ax
)
ax.set_title(f"K-Means Customer Segments (K={k})")
ax.legend(title="Cluster")
st.pyplot(fig)
plt.close(fig)

st.subheader("4. Cluster summary")
summary = (
    df.groupby("Cluster")
    .agg(
        Customers=("Cluster", "size"),
        Average_Annual_Income=("Annual Income (k$)", "mean"),
        Average_Spending_Score=("Spending Score (1-100)", "mean")
    )
    .round(2)
    .reset_index()
)
st.dataframe(summary, use_container_width=True)

st.subheader("5. Predict the segment for a new customer")
col1, col2 = st.columns(2)
with col1:
    annual_income = st.number_input(
        "Annual income (k$)",
        min_value=0.0,
        max_value=1000.0,
        value=60.0,
        step=1.0
    )
with col2:
    spending_score = st.number_input(
        "Spending score (1–100)",
        min_value=1.0,
        max_value=100.0,
        value=70.0,
        step=1.0
    )

if st.button("Predict customer cluster", type="primary"):
    new_customer = pd.DataFrame({
        "Annual Income (k$)": [annual_income],
        "Spending Score (1-100)": [spending_score]
    })
    new_scaled = scaler.transform(new_customer[features])
    predicted_cluster = int(model.predict(new_scaled)[0])
    st.success(f"This customer belongs to Cluster {predicted_cluster}.")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Cluster",
        palette="tab10",
        s=70,
        ax=ax
    )
    ax.scatter(
        [annual_income],
        [spending_score],
        marker="X",
        s=250,
        color="black",
        label="New customer"
    )
    ax.legend()
    ax.set_title("New Customer Position")
    st.pyplot(fig)
    plt.close(fig)

# Download clustered data
csv_data = df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download customers with cluster labels",
    data=csv_data,
    file_name="customer_segments.csv",
    mime="text/csv"
)

st.info(
    "Note: Cluster numbers are arbitrary labels. Interpret each segment "
    "using the cluster summary; the model discovers patterns and does not "
    "know customer categories in advance."
)

st.caption("Built with Python, Pandas, Scikit-learn, Matplotlib, Seaborn and Streamlit.")
