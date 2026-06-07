# Unsupervised Machine Learning: Customer Segmentation using K-Means Clustering

This project implements an unsupervised machine learning model using **K-Means Clustering** to segment customers based on their purchasing behavior. It includes optimal cluster selection using the **Elbow Method** and **Silhouette Analysis**, cluster profiling, and visualization.

## Project Structure
* **`ml_kmeans.py`**: The main Python script that generates the dataset, finds the optimal $K$, trains the clustering model, profiles each segment, and generates the visualization dashboard.
* **`customer_segmentation.csv`**: The generated dataset containing customer profiling features (`CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`).
* **`kmeans_results.png`**: The output visualization dashboard containing:
  1. The Elbow Method analysis plot.
  2. The Silhouette Score analysis plot.
  3. The 2D Customer Clusters scatter plot with cluster centroids.
  4. The Cluster Profiles comparison bar chart.

## Getting Started

### Prerequisites
Make sure you have Python and the required libraries installed:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### Running the Project
To execute the clustering analysis and generate the output visualizations:
```bash
python ml_kmeans.py
```

## K-Means Model Selection & Evaluation

### 1. Optimal Cluster Detection ($K$)
We evaluated $K$ from 1 to 10. Based on the Elbow Method and Silhouette Scores, **$K = 5$** was selected as the optimal number of clusters:
* **Elbow Point**: The WCSS (Inertia) decreases sharply from $K=1$ to $K=5$, and then stabilizes.
* **Silhouette Score**: $K=5$ yields the highest Silhouette Score (**0.7596**), showing that the clusters are extremely well-defined, compact, and distinct.

| Number of Clusters ($K$) | Inertia (WCSS) | Silhouette Score |
|--------------------------|----------------|------------------|
| $K = 2$                  | 235.44         | 0.3953           |
| $K = 3$                  | 142.13         | 0.5148           |
| $K = 4$                  | 61.67          | 0.6588           |
| **$K = 5$ (Optimal)**    | **17.05**      | **0.7596**       |
| $K = 6$                  | 14.53          | 0.6956           |

### 2. Segment Profiles
Using the optimal model ($K = 5$), we categorized the customer base into 5 distinct segments:

1. **Target/Premium**: High annual income and high spending score. These are premium customers who spend heavily and have high purchasing power.
2. **Careless/Spendthrift**: Low annual income but high spending score. They spend a lot relative to their income.
3. **Careful/Miser**: High annual income but low spending score. High purchasing power but conservative spending behavior.
4. **Conservative/Sensible**: Low annual income and low spending score. Highly conservative buyers.
5. **Standard/Average**: Medium annual income and medium spending score. Average middle-class consumers.

---
*Developed for Machine Learning Project Submission.*
