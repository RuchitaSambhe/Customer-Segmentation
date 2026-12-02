# Customer Segmentation Using K-Means Clustering

## Project Overview
This project uses the K-Means Clustering algorithm to group mall customers into different segments based on their annual income and spending score.

The purpose is to identify customer groups with similar purchasing behaviours and help businesses understand their customers.

## Objectives
- Analyze customer data.
- Perform data preprocessing.
- Apply feature scaling.
- Determine the optimal number of clusters using the Elbow Method.
- Perform customer segmentation using K-Means.
- Evaluate clustering using the Silhouette Score.
- Visualize customer segments.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Dataset
Mall Customers Dataset containing:
- Customer ID
- Gender
- Age
- Annual Income
- Spending Score

## Algorithm
K-Means Clustering is an unsupervised machine learning algorithm that groups similar data points into clusters.

This project uses 5 clusters to identify different customer segments.

## Project Structure

```text
Customer-Segmentation/
├── customer_segmentation.py
├── Mall_Customers.csv
├── elbow_method.png
├── customer_segments.png
├── customer_segments_output.csv
└── README.md
```

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/USERNAME/Customer-Segmentation.git
```

2. Open the project folder:

```bash
cd Customer-Segmentation
```

3. Install dependencies:

```bash
pip install pandas numpy matplotlib scikit-learn
```

4. Run the program:

```bash
python customer_segmentation.py
```

## Output
- Elbow Method Graph
- Customer Segmentation Graph
- Silhouette Score
- Cluster Summary
- CSV file containing customer cluster assignments

## Conclusion
This project demonstrates how K-Means Clustering can be used to segment customers based on income and spending behaviour. The results can help businesses understand customer groups and improve marketing strategies.
