import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from src.data_preprocessing import load_and_preprocess_sleep_data

# ======================================
# Data process, numeric feature selection and scaling
df = load_and_preprocess_sleep_data("Sleep_health_and_lifestyle_dataset.csv") 
numeric_features_no_age = ["Sleep Duration", "Quality of Sleep", "Physical Activity Level",
                           "Stress Level", "Heart Rate","Daily Steps", "Systolic", "Diastolic"]
X = df[numeric_features_no_age].dropna()
df_clust = df.loc[X.index].copy()
X_scaled = StandardScaler().fit_transform(X) 

# ======================================
# K-Means Clustering
k_range = range(2, 11)
inertias, silhouettes = [], []

for k in k_range:
    km = KMeans(n_clusters=k, random_state=123, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_scaled, labels))
# Elbow Method plot
plt.figure()
plt.plot(list(k_range), inertias, marker="o")
plt.xlabel("k")
plt.ylabel("Inertia (SSE)")
plt.title("Elbow Method (K-Means, NO AGE)")
plt.show()
# Silhouette Scores plot
plt.figure()
plt.plot(list(k_range), silhouettes, marker="o")
plt.xlabel("k")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score (K-Means, NO AGE)")
plt.show()
pd.set_option("display.max_columns", None) 
pd.set_option("display.width", None)
print(df[numeric_features_no_age].describe().loc[["min", "max", "mean"]].round(2))

best_k = 4  # <-- Based on the Elbow Method plot
kmeans = KMeans(n_clusters=best_k, random_state=123, n_init=10) # <-- Final KMeans
df_clust["cluster_kmeans"] = kmeans.fit_predict(X_scaled)

# ======================================
# Hierarchical Clustering (Agglomerative)

Z=linkage(X_scaled,method="ward")

plt.figure(figsize=(12,6))
dendrogram(Z)
plt.title("Dendrogram (Hierarchical Clustering - Ward)")
plt.xlabel("Observations")
plt.ylabel("Distance")
plt.show()

agg= AgglomerativeClustering(n_clusters=3,linkage="ward") #<-- k=4 based on the dendrogram
df_clust["cluster_hierarchical"]=agg.fit_predict(X_scaled)

# ======================================
# DBSCAN 
min_samples=len(numeric_features_no_age)+1
neighbors=NearestNeighbors(n_neighbors=min_samples)
neighbors_fit=neighbors.fit(X_scaled)
distances,indicess = neighbors_fit.kneighbors(X_scaled)
k_distances=np.sort(distances[:,-1])
# k-distance graph
plt.figure(figsize=(8, 5))
plt.plot(k_distances)
plt.xlabel("Points sorted by distance")
plt.ylabel(f"{min_samples}-NN distance")
plt.title("k-distance graph (choose eps at the elbow)")
plt.grid(True)
plt.show()

eps=1.2 # <-- Based on the k-distance graph
dbscan =DBSCAN(eps=eps,min_samples=min_samples)
df_clust["cluster_dbscan"]=dbscan.fit_predict(X_scaled)

# ======================================
# Cluster Analysis and Interpretation
print("\nKMEANS (NO AGE) CLUSTER SIZES")
print(df_clust["cluster_kmeans"].value_counts().sort_index())

print("\nHIERARCHICAL (NO AGE) CLUSTER SIZES")
print(df_clust["cluster_hierarchical"].value_counts().sort_index())

print("\nDBSCAN (NO AGE) CLUSTER SIZES (includes -1 as noise)")
print(df_clust["cluster_dbscan"].value_counts().sort_index())
noise_count = (df_clust["cluster_dbscan"] == -1).sum()
print(f"\nNoise points: {noise_count}/{len(df_clust)} ({noise_count/len(df_clust):.2%})")

print("\nKMEANS (NO AGE) CLUSTER PROFILE")
print(df_clust.groupby("cluster_kmeans")[numeric_features_no_age].mean().round(2))

print("\nHIERARCHICAL (NO AGE) CLUSTER PROFILE")
print(df_clust.groupby("cluster_hierarchical")[numeric_features_no_age].mean().round(2))

print("\nDBSCAN CLUSTER PROFILE (excluding noise)")
print(df_clust[df_clust["cluster_dbscan"] != -1].groupby("cluster_dbscan")[numeric_features_no_age].mean().round(2))

print("\nKMEANS (NO AGE) vs Sleep Disorder (post-hoc)")
print(pd.crosstab(df_clust["cluster_kmeans"], df_clust["Sleep Disorder"]))

print("\nHIERARCHICAL CLUSTERING (NO AGE) vs Sleep Disorder (post-hoc)")
print(pd.crosstab(df_clust["cluster_hierarchical"],df_clust["Sleep Disorder"]))

print("\nDBSCAN vs Sleep Disorder (post-hoc, including noise)")
print(pd.crosstab(df_clust["cluster_dbscan"], df_clust["Sleep Disorder"]))