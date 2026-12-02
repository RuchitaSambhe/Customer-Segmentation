import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# 1. Load Dataset
data = pd.read_csv("Mall_Customers.csv")

print("CUSTOMER SEGMENTATION USING K-MEANS")
print("------------------------------------")

print("\nFirst 5 Rows:")
print(data.head())

print("\nDataset Information:")
print(data.info())

# 2. Select Features
X = data[["Annual Income (k$)", "Spending Score (1-100)"]]

# 3. Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Find Optimal Number of Clusters using Elbow Method
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Display Elbow Graph
plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid(True)
plt.savefig("elbow_method.png")
plt.show()

# 5. Apply K-Means Clustering
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
data["Cluster"] = kmeans.fit_predict(X_scaled)

# 6. Evaluate Clustering
score = silhouette_score(X_scaled, data["Cluster"])

print("\nSilhouette Score:", round(score, 3))

# 7. Display Customer Segments
print("\nCustomer Segmentation Results:")
print(data[["CustomerID", "Annual Income (k$)",
            "Spending Score (1-100)", "Cluster"]].head(10))

# 8. Cluster Statistics
print("\nCluster Summary:")
summary = data.groupby("Cluster").agg(
    Customer_Count=("CustomerID", "count"),
    Average_Income=("Annual Income (k$)", "mean"),
    Average_Spending_Score=("Spending Score (1-100)", "mean")
)

print(summary.round(2))

# 9. Visualize Customer Segments
plt.figure(figsize=(9, 6))

plt.scatter(
    data["Annual Income (k$)"],
    data["Spending Score (1-100)"],
    c=data["Cluster"],
    cmap="viridis",
    s=60
)

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.savefig("customer_segments.png")
plt.show()

# 10. Save Results
data.to_csv("customer_segments_output.csv", index=False)

print("\nProject completed successfully!")
print("Results saved in customer_segments_output.csv")
