"""
Machine Learning Project: Customer Segmentation using K-Means Clustering
Demonstrating unsupervised learning, optimal cluster selection (Elbow Method & 
Silhouette Analysis), model fitting, and cluster profile visualization.

Author: AI Assistant
Date: June 2026
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.preprocessing import StandardScaler

def generate_synthetic_data(csv_path):
    """
    Generates a realistic synthetic customer segmentation dataset
    analogous to the classic Mall Customers dataset.
    """
    print(f"Generating synthetic customer dataset...")
    np.random.seed(42)
    n_samples = 200

    # 5 clusters for (Annual Income, Spending Score)
    clusters_data = [
        (25, 4, 20, 6, 40),   # Conservative (Low Income, Low Spend)
        (25, 4, 80, 6, 40),   # Careless (Low Income, High Spend)
        (85, 8, 80, 6, 40),   # Target/Spendthrift (High Income, High Spend)
        (85, 8, 18, 6, 40),   # Miser/Careful (High Income, Low Spend)
        (55, 5, 50, 5, 40)    # Standard (Medium Income, Medium Spend)
    ]

    incomes = []
    spends = []
    for mean_inc, std_inc, mean_sp, std_sp, size in clusters_data:
        incomes.extend(np.random.normal(mean_inc, std_inc, size))
        spends.extend(np.random.normal(mean_sp, std_sp, size))

    # Clean and clip the generated values
    spends = np.clip(spends, 1, 100)
    incomes = np.clip(incomes, 15, 140)

    # Generate ages (18 to 70) and genders
    ages = np.random.randint(18, 71, n_samples)
    genders = np.random.choice(['Male', 'Female'], n_samples, p=[0.44, 0.56])

    # Construct DataFrame
    df = pd.DataFrame({
        'CustomerID': range(1, n_samples + 1),
        'Gender': genders,
        'Age': ages,
        'Annual Income (k$)': np.round(incomes, 1),
        'Spending Score (1-100)': np.round(spends).astype(int)
    })

    # Save to local CSV
    df.to_csv(csv_path, index=False)
    print(f"Dataset generated and saved locally to: {os.path.abspath(csv_path)}")

def main():
    print("=" * 70)
    print("            CUSTOMER SEGMENTATION USING K-MEANS CLUSTERING           ")
    print("=" * 70)

    csv_path = "customer_segmentation.csv"

    # 1. Load or Generate Dataset
    if not os.path.exists(csv_path):
        generate_synthetic_data(csv_path)
    else:
        print(f"Loading existing dataset from: {csv_path}")
    
    df = pd.read_csv(csv_path)

    # 2. Explore and Profile the Data
    print("\n" + "-" * 50)
    print("DATASET EXPLORATION")
    print("-" * 50)
    print(f"Number of Samples : {df.shape[0]}")
    print(f"Number of Features: {df.shape[1]}")
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    print("\nSummary Statistics:")
    print(df.describe().T[['mean', 'std', 'min', '50%', 'max']])
    print("-" * 50)

    # 3. Feature Selection & Scaling
    # For K-Means clustering, we select Annual Income and Spending Score for segmenting.
    # We will scale these features to give equal weight to both.
    features = ['Annual Income (k$)', 'Spending Score (1-100)']
    X = df[features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 4. Finding Optimal Clusters (Elbow Method and Silhouette Analysis)
    print("\n" + "=" * 70)
    print("                 SELECTING OPTIMAL NUMBER OF CLUSTERS (K)                ")
    print("=" * 70)
    
    inertias = []
    silhouette_scores = []
    k_range = range(2, 11)

    # Note: K-Means needs at least 2 clusters for silhouette score calculation
    for k in range(1, 11):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
        
        if k >= 2:
            score = silhouette_score(X_scaled, kmeans.labels_)
            silhouette_scores.append(score)
            print(f"K = {k:2d} | Inertia (WCSS) = {kmeans.inertia_:.2f} | Silhouette Score = {score:.4f}")

    # 5. Fit Final K-Means Model (Optimal K = 5 based on Elbow and Silhouette Analysis)
    optimal_k = 5
    print(f"\nFitting final K-Means model with optimal K = {optimal_k}...")
    kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    df['Cluster'] = kmeans_final.fit_predict(X_scaled)
    
    # Evaluate final model
    final_inertia = kmeans_final.inertia_
    final_silhouette = silhouette_score(X_scaled, df['Cluster'])
    print(f"Final Inertia (WCSS)       : {final_inertia:.4f}")
    print(f"Final Silhouette Score     : {final_silhouette:.4f}")

    # 6. Analyze Cluster Profiles
    print("\n" + "-" * 50)
    print("CLUSTER PROFILES SUMMARY")
    print("-" * 50)
    
    # Calculate means of variables for each cluster
    cluster_profiles = df.groupby('Cluster').agg({
        'CustomerID': 'count',
        'Age': 'mean',
        'Annual Income (k$)': 'mean',
        'Spending Score (1-100)': 'mean'
    }).rename(columns={'CustomerID': 'Count'})
    
    # Map clusters to descriptive segment names
    # C0: High Income, Low Spend -> Careful/Miser
    # C1: Medium Income, Medium Spend -> Average/Standard
    # C2: Low Income, High Spend -> Spendthrift/Careless
    # C3: High Income, High Spend -> Target/Premium
    # C4: Low Income, Low Spend -> Sensible/Conservative
    # (Note: Cluster numbering depends on initialization. Let's dynamically map based on features)
    
    segment_names = {}
    for cluster_idx, row in cluster_profiles.iterrows():
        inc = row['Annual Income (k$)']
        spd = row['Spending Score (1-100)']
        if inc > 70 and spd > 60:
            segment_names[cluster_idx] = "Target/Premium"
        elif inc > 70 and spd < 40:
            segment_names[cluster_idx] = "Careful/Miser"
        elif inc < 40 and spd > 60:
            segment_names[cluster_idx] = "Careless/Spendthrift"
        elif inc < 40 and spd < 40:
            segment_names[cluster_idx] = "Conservative/Sensible"
        else:
            segment_names[cluster_idx] = "Standard/Average"

    df['Segment'] = df['Cluster'].map(segment_names)
    cluster_profiles['Segment'] = cluster_profiles.index.map(segment_names)
    cluster_profiles = cluster_profiles[['Segment', 'Count', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']]
    
    print(cluster_profiles.to_string(index=True))
    print("-" * 50)

    # 7. Generate Visualization Dashboard
    print("\nGenerating and saving visualization plots...")
    
    sns.set_theme(style="whitegrid")
    fig = plt.figure(figsize=(16, 12))
    grid = plt.GridSpec(2, 2, wspace=0.25, hspace=0.3)

    # Color Palette for 5 clusters
    colors = ['#2ecc71', '#3498db', '#e74c3c', '#f1c40f', '#9b59b6']
    
    # Plot 1: Elbow Method
    ax_elbow = fig.add_subplot(grid[0, 0])
    ax_elbow.plot(range(1, 11), inertias, marker='o', color='#2c3e50', linewidth=2, markersize=8)
    ax_elbow.axvline(x=optimal_k, color='#e74c3c', linestyle='--', label=f'Elbow Point (K={optimal_k})')
    ax_elbow.set_title('Elbow Method (Inertia vs. Clusters)', fontsize=13, fontweight='bold', pad=10)
    ax_elbow.set_xlabel('Number of Clusters (K)')
    ax_elbow.set_ylabel('Inertia / WCSS')
    ax_elbow.set_xticks(range(1, 11))
    ax_elbow.legend()

    # Plot 2: Silhouette Coefficient Analysis
    ax_sil = fig.add_subplot(grid[0, 1])
    ax_sil.plot(k_range, silhouette_scores, marker='s', color='#16a085', linewidth=2, markersize=8)
    ax_sil.axvline(x=optimal_k, color='#e74c3c', linestyle='--', label=f'Optimal K (K={optimal_k})')
    ax_sil.set_title('Silhouette Analysis for Clustering Quality', fontsize=13, fontweight='bold', pad=10)
    ax_sil.set_xlabel('Number of Clusters (K)')
    ax_sil.set_ylabel('Average Silhouette Score')
    ax_sil.set_xticks(k_range)
    ax_sil.legend()

    # Plot 3: 2D Clusters Visualization
    ax_cluster = fig.add_subplot(grid[1, 0])
    
    # Convert centroids back to original scale for visualization
    centroids_scaled = kmeans_final.cluster_centers_
    centroids = scaler.inverse_transform(centroids_scaled)
    
    # Plot data points grouped by their segment name
    unique_segments = list(set(segment_names.values()))
    segment_colors = {seg: colors[i] for i, seg in enumerate(unique_segments)}
    
    for seg_name in unique_segments:
        seg_data = df[df['Segment'] == seg_name]
        ax_cluster.scatter(
            seg_data['Annual Income (k$)'], 
            seg_data['Spending Score (1-100)'], 
            s=50, 
            label=seg_name, 
            color=segment_colors[seg_name],
            alpha=0.8,
            edgecolors='w',
            linewidths=0.5
        )
        
    # Plot Centroids
    ax_cluster.scatter(
        centroids[:, 0], 
        centroids[:, 1], 
        s=250, 
        marker='*', 
        color='black', 
        edgecolor='white',
        linewidths=1.5,
        label='Cluster Centroids'
    )
    
    ax_cluster.set_title('Customer Segments (K-Means Clustering)', fontsize=13, fontweight='bold', pad=10)
    ax_cluster.set_xlabel('Annual Income (k$)')
    ax_cluster.set_ylabel('Spending Score (1-100)')
    ax_cluster.legend(loc='best', frameon=True, shadow=True)

    # Plot 4: Cluster Profiles Bar Chart
    ax_bar = fig.add_subplot(grid[1, 1])
    
    # Normalize features for visual comparison on the bar chart
    profile_melted = pd.melt(
        cluster_profiles.reset_index(), 
        id_vars=['Segment'], 
        value_vars=['Age', 'Annual Income (k$)', 'Spending Score (1-100)'],
        var_name='Feature', 
        value_name='Average Value'
    )
    
    sns.barplot(
        data=profile_melted, 
        x='Segment', 
        y='Average Value', 
        hue='Feature', 
        palette='Set2', 
        ax=ax_bar
    )
    
    ax_bar.set_title('Cluster Feature Profiles Comparison', fontsize=13, fontweight='bold', pad=10)
    ax_bar.set_xlabel('Customer Segment')
    ax_bar.set_ylabel('Average Value')
    ax_bar.set_xticklabels(ax_bar.get_xticklabels(), rotation=15, ha='right')
    ax_bar.legend(loc='upper right')

    plt.suptitle("Unsupervised Machine Learning: Customer Segmentation Analysis", fontsize=18, fontweight='bold', y=0.96)
    output_image_path = "kmeans_results.png"
    plt.savefig(output_image_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\nVisualizations saved successfully to: {os.path.abspath(output_image_path)}")
    print("=" * 70)

if __name__ == "__main__":
    main()
