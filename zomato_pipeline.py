"""
Zomato Restaurant Clustering & Sentiment Analysis Pipeline
Fully optimized for actual Zomato_Restaurant_Data.csv and Zomato_Review_Data.csv
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import re

# Set plotting styling for high-quality visuals
sns.set_theme(style="whitegrid")

# ==========================================
# 1. DATA INGESTION & STRUCTURAL CLEAN-UP
# ==========================================
def load_and_clean_zomato_data():
    print("--- [Step 1 & 2: Ingestion & Clean-up] Loading Raw CSV Files ---")
    
    # Load actual uploaded files
    res_df = pd.read_csv('Zomato_Restaurant_Data.csv')
    rev_df = pd.read_csv('Zomato_Review_Data.csv')
    
    # Clean 'Cost' column: Remove string commas and cast to float
    res_df['Cost'] = res_df['Cost'].astype(str).str.replace(',', '').astype(float)
    
    # Clean 'Rating' column: Coerce non-numeric words like 'Like' safely to NaN
    rev_df['Rating'] = pd.to_numeric(rev_df['Rating'], errors='coerce')
    
    # Merge datasets matching the respective left and right column keys
    df_merged = pd.merge(res_df, rev_df, left_on='Name', right_on='Restaurant')
    
    # Handle missing values using safe median imputation
    df_merged['Cost'] = df_merged['Cost'].fillna(df_merged['Cost'].median())
    df_merged['Rating'] = df_merged['Rating'].fillna(df_merged['Rating'].median())
    
    # Robust Regex Parser to extract review and follower numbers from 'Metadata'
    def parse_metadata(meta_str):
        if pd.isna(meta_str):
            return 0, 0
        meta_str = str(meta_str)
        reviews_match = re.search(r'(\d+)\s+Review', meta_str, re.IGNORECASE)
        followers_match = re.search(r'(\d+)\s+Follower', meta_str, re.IGNORECASE)
        
        reviews = int(reviews_match.group(1)) if reviews_match else 0
        followers = int(followers_match.group(1)) if followers_match else 0
        return reviews, followers

    df_merged[['Reviewer_Total_Reviews', 'Reviewer_Followers']] = df_merged['Metadata'].apply(
        lambda x: pd.Series(parse_metadata(x))
    )
    
    return df_merged

# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================
def perform_feature_engineering(df):
    print("--- [Step 3: Feature Engineering] Extracting Menu Diversity & Sentiments ---")
    df_fe = df.copy()
    
    # Feature 1: Count of distinct cuisines served
    df_fe['Cuisine_Count'] = df_fe['Cuisines'].apply(lambda x: len(str(x).split(',')))
    
    # Feature 2: Identifying industry critics (Higher followers threshold)
    df_fe['Is_Critic'] = np.where(df_fe['Reviewer_Followers'] > 100, 1, 0)
    
    # Feature 3: Lexicon Sentiment Engine calibrated for restaurant terms
    pos_words = {'amazing', 'delicious', 'loved', 'wonderful', 'fine', 'must-try', 'good', 'best', 'great', 'nice', 'pleasant'}
    neg_words = {'slow', 'average', 'crowded', 'noisy', 'bad', 'poor', 'worst', 'horrible', 'disappointed', 'rude'}
    
    def calculate_sentiment(text):
        tokens = str(text).lower().split()
        pos_count = sum(1 for word in tokens if word in pos_words)
        neg_count = sum(1 for word in tokens if word in neg_words)
        if pos_count == 0 and neg_count == 0:
            return 0.0
        return (pos_count - neg_count) / (pos_count + neg_count)
        
    df_fe['Sentiment_Score'] = df_fe['Review'].apply(calculate_sentiment)
    return df_fe

# ==========================================
# 3. VISUALIZATION SUITE (No .figure calls to prevent overlap)
# ==========================================
def generate_plots(df, scaled_data):
    print("--- Generating Performance Plots ---")
    
    # Plot 1: Cost vs. Rating Distribution (Hypothesis Assessment)
    plt.clf()
    sns.scatterplot(data=df, x='Cost', y='Rating', hue='Sentiment_Score', palette='coolwarm', s=30, alpha=0.6)
    plt.title('Hypothesis Testing: Is Cost Correlated with Rating?')
    plt.xlabel('Estimated Cost Per Person')
    plt.ylabel('User Rating Given')
    plt.tight_layout()
    plt.savefig('cost_vs_rating_hypothesis.png')
    
    # Plot 2: Elbow Curve Optimization Analysis
    wcss = []
    k_range = range(1, 6)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=5)
        km.fit(scaled_data)
        wcss.append(km.inertia_)
        
    plt.clf()
    plt.plot(k_range, wcss, marker='o', linestyle='--', color='b')
    plt.title('Elbow Optimization Chart for Fine-Tuning Cluster Count')
    plt.xlabel('Number of Target Clusters (k)')
    plt.ylabel('Within-Cluster Sum of Squares (WCSS)')
    plt.tight_layout()
    plt.savefig('elbow_chart.png')

    # Plot 3: Segments Cluster Visualization Space
    plt.clf()
    sns.scatterplot(data=df, x='Cost', y='Rating', hue='Cluster', palette='Set1', s=40, alpha=0.7)
    plt.title('Final Cluster Segmentation Strategy (Cost vs. Rating Scale)')
    plt.xlabel('Estimated Cost')
    plt.ylabel('User Rating')
    plt.legend(title='Identified Segments')
    plt.tight_layout()
    plt.savefig('zomato_final_clusters.png')

# ==========================================
# 4. RUN MAIN AUTOMATION PIPELINE
# ==========================================
if __name__ == "__main__":
    # Ingest and Clean
    df_clean = load_and_clean_zomato_data()
    df_engineered = perform_feature_engineering(df_clean)
    
    # Scale Features
    features_to_cluster = ['Cost', 'Rating', 'Sentiment_Score']
    scaler = StandardScaler()
    scaled_metrics = scaler.fit_transform(df_engineered[features_to_cluster])
    
    # Train Optimal Model
    best_k = 3
    kmeans_model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df_engineered['Cluster'] = kmeans_model.fit_predict(scaled_metrics)
    
    # Compute Score Metric
    score = silhouette_score(scaled_metrics, df_engineered['Cluster'])
    print(f"\n>>> Model Optimization Evaluation Metric (Silhouette Score): {score:.4f}")
    
    # Export plots
    generate_plots(df_engineered, scaled_metrics)
    
    # Display True Business Segmentation Profiles
    print("\n--- [Step 6: Model Explainability] Real Cluster Segment Insights ---")
    cluster_summary = df_engineered.groupby('Cluster')[features_to_cluster].mean()
    for cluster_id in range(best_k):
        print(f"\n🚀 Strategic Segment Profile {cluster_id}:")
        print(f" - Average Cost: ₹{cluster_summary.loc[cluster_id, 'Cost']:.2f}")
        print(f" - Average Rating: {cluster_summary.loc[cluster_id, 'Rating']:.2f}")
        print(f" - Average Sentiment Score: {cluster_summary.loc[cluster_id, 'Sentiment_Score']:.2f}")
        sample_outlets = df_engineered[df_engineered['Cluster'] == cluster_id]['Name'].unique()[:3]
        print(f" - Core Sample Outlets: {list(sample_outlets)}")