import matplotlib.pyplot as plt
import numpy as np

from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from scipy.cluster.hierarchy import (
    linkage,
    dendrogram,
    fcluster,
)


def prepare_data(data):

    X = data.drop("NObeyesdad", axis=1)

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled


def run_kmeans(X_scaled, clusters):

    print("=" * 60)
    print(f"K-Means ({clusters} Clusters)")
    print("=" * 60)

    model = KMeans(
        n_clusters=clusters,
        random_state=42,
        n_init=10,
    )

    labels = model.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, labels)

    print(f"Silhouette Score : {score:.4f}")

    plt.figure(figsize=(8,6))

    plt.scatter(
        X_scaled[:,0],
        X_scaled[:,1],
        c=labels,
    )

    plt.title(f"K-Means ({clusters})")

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")

    plt.show()


def hierarchical_clustering(X_scaled):

    print("=" * 60)
    print("Hierarchical Clustering")
    print("=" * 60)

    for method in ["single", "complete"]:

        linked = linkage(
            X_scaled,
            method=method,
        )

        plt.figure(figsize=(12,6))

        dendrogram(linked)

        plt.title(f"{method.capitalize()} Linkage")

        plt.show()

        clusters = fcluster(
            linked,
            t=3,
            criterion="maxclust",
        )

        print(method, np.unique(clusters))


def dbscan_clustering(X_scaled):

    print("=" * 60)
    print("DBSCAN")
    print("=" * 60)

    model = DBSCAN(
        eps=0.5,
        min_samples=5,
    )

    labels = model.fit_predict(X_scaled)

    print("Clusters :", np.unique(labels))

    print("Noise Points :", np.sum(labels == -1))

    plt.figure(figsize=(8,6))

    plt.scatter(
        X_scaled[:,0],
        X_scaled[:,1],
        c=labels,
    )

    plt.title("DBSCAN")

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")

    plt.show()


def run_clustering(data):

    print("\n")
    print("=" * 60)
    print("Clustering Algorithms")
    print("=" * 60)

    X_scaled = prepare_data(data)

    run_kmeans(X_scaled, 2)

    run_kmeans(X_scaled, 3)

    run_kmeans(X_scaled, 6)

    hierarchical_clustering(X_scaled)

    dbscan_clustering(X_scaled)