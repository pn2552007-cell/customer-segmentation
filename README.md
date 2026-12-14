# 👥 Customer Segmentation Using K-Means Clustering

An Unsupervised Machine Learning project that identifies customer groups based on their annual income and spending behavior using the K-Means Clustering algorithm.

## 🚀 Live Demo

**Try the application here:**

[Customer Segmentation – Streamlit App](https://9qenhx6wtkepsn2cw9nje3.streamlit.app/)

## 📌 Project Overview

Customer Segmentation is a machine learning technique used to divide customers into different groups based on similarities in their characteristics and purchasing behavior.

This project uses **K-Means Clustering**, an unsupervised learning algorithm, to identify customer segments based on their annual income and spending score.

The goal is to help businesses understand customer behavior and develop better marketing strategies.

## 🎯 Objectives

- Identify different customer segments.
- Analyze relationships between annual income and spending score.
- Apply unsupervised machine learning.
- Visualize customer clusters.
- Build an interactive web application using Streamlit.

## 🧠 Machine Learning Algorithm

**K-Means Clustering**

K-Means is an unsupervised machine learning algorithm that divides data points into K clusters based on their similarity.

The algorithm:
1. Selects the number of clusters (K).
2. Initializes cluster centroids.
3. Assigns data points to their nearest centroid.
4. Updates centroids based on cluster membership.
5. Repeats until the clusters stabilize.

## ⚙️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning |
| K-Means | Clustering algorithm |
| StandardScaler | Feature scaling |
| Streamlit | Web application |
| Jupyter Notebook | Model development |

## 📊 Project Workflow

1. Data Collection
2. Data Loading and Exploration
3. Data Preprocessing
4. Exploratory Data Analysis (EDA)
5. Feature Selection
6. Feature Scaling
7. Optimal Cluster Selection
8. K-Means Model Training
9. Customer Segmentation
10. Data Visualization
11. Model Serialization
12. Streamlit Deployment

## 📁 Project Structure

```text
customer-segmentation/
│
├── customer_segmentation.ipynb
├── Mall_Customers.csv
├── main.py
├── app.py
├── customer_kmeans_model.pkl
├── customer_scaler.pkl
├── requirements.txt
└── README.md
```

## 📈 Customer Segments

The clustering model helps identify customer groups such as:

- High Income – High Spending
- High Income – Low Spending
- Low Income – High Spending
- Low Income – Low Spending
- Average Income – Average Spending

These groups can help businesses understand customer purchasing patterns and plan targeted marketing campaigns.

## 💻 Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/pn2552007-cell/customer-segmentation.git
```

**2. Navigate to the project directory**

```bash
cd customer-segmentation
```

**3. Create a virtual environment**

```bash
python -m venv .venv
```

**4. Activate the virtual environment (Windows)**

```bash
.venv\Scripts\activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Run the Streamlit application**

```bash
streamlit run app.py
```

## 📦 Saved Model Files

- `customer_kmeans_model.pkl` – Stores the trained K-Means clustering model.
- `customer_scaler.pkl` – Stores the fitted feature scaler.

These files allow the application to reuse the trained model without training it every time.

## 🌐 Deployment

The application is deployed using **Streamlit Community Cloud**.

🔗 [Launch Customer Segmentation App](https://9qenhx6wtkepsn2cw9nje3.streamlit.app/)

## 🎓 Learning Outcomes

- Understanding Unsupervised Machine Learning.
- Implementing K-Means Clustering.
- Data preprocessing and feature scaling.
- Exploratory Data Analysis.
- Customer behavior analysis.
- Building interactive ML applications using Streamlit.
- Deploying machine learning projects online.

## 👨‍💻 Author

**Priyan**

GitHub: [@pn2552007-cell](https://github.com/pn2552007-cell)

---

⭐ If you find this project interesting, consider giving the repository a star!
