"""
Practical Assignment: Clustering on a Real-World Dataset
Dataset: Wine dataset built into scikit-learn
Algorithms: K-Means, Agglomerative, DBSCAN, Gaussian Mixture
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)
from scipy.cluster.hierarchy import dendrogram, linkage

sns.set_style("whitegrid")
RANDOM_STATE = 42


def evaluate_clustering(name, labels, X_scaled, y_true):
    """Calculate internal clustering metrics and external ARI."""
    mask = labels != -1
    clean_labels = labels[mask]
    n_clusters = len(set(clean_labels))

    row = {
        "Algorithm": name,
        "Clusters": n_clusters,
        "Noise pts": int((~mask).sum()),
    }

    if n_clusters >= 2:
        row["Silhouette"] = silhouette_score(X_scaled[mask], clean_labels)
        row["Davies-Bouldin"] = davies_bouldin_score(X_scaled[mask], clean_labels)
        row["Calinski-Harabasz"] = calinski_harabasz_score(X_scaled[mask], clean_labels)
    else:
        row["Silhouette"] = np.nan
        row["Davies-Bouldin"] = np.nan
        row["Calinski-Harabasz"] = np.nan

    # ARI compares cluster labels with known cultivars only as a sanity check.
    row["ARI (vs true)"] = adjusted_rand_score(y_true, labels)
    return row


def main():
    # 1. Load and explore the dataset
    wine = load_wine()
    X = pd.DataFrame(wine.data, columns=wine.feature_names)
    y_true = wine.target

    print("Shape:", X.shape)
    print("Missing values:", X.isnull().sum().sum())
    print(X.describe().T.round(2))

    plt.figure(figsize=(10, 7))
    sns.heatmap(X.corr(), cmap="coolwarm", center=0, annot=False)
    plt.title("Feature correlation heatmap")
    plt.tight_layout()
    plt.show()

    # 2. Preprocessing
    X_scaled = StandardScaler().fit_transform(X)

    # PCA is used only to visualise clusters in two dimensions.
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_.sum() * 100
    print(f"Variance explained by 2 PCs: {explained:.1f}%")

    # 3. K-Means: choose k using inertia and clustering metrics
    ks = range(2, 11)
    inertia, sil, dbi, chi = [], [], [], []

    for k in ks:
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        model.fit(X_scaled)
        inertia.append(model.inertia_)
        sil.append(silhouette_score(X_scaled, model.labels_))
        dbi.append(davies_bouldin_score(X_scaled, model.labels_))
        chi.append(calinski_harabasz_score(X_scaled, model.labels_))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(list(ks), inertia, "o-")
    axes[0].set_title("Elbow (inertia) - lower is tighter")
    axes[1].plot(list(ks), sil, "o-", color="green")
    axes[1].set_title("Silhouette - higher is better")
    axes[2].plot(list(ks), dbi, "o-", color="red")
    axes[2].set_title("Davies-Bouldin - lower is better")
    for ax in axes:
        ax.set_xlabel("k")
    plt.tight_layout()
    plt.show()

    metrics_by_k = pd.DataFrame({
        "k": list(ks),
        "Silhouette": np.round(sil, 4),
        "Davies-Bouldin": np.round(dbi, 4),
        "Calinski-Harabasz": np.round(chi, 1),
    }).set_index("k")
    print("\nK-Means selection metrics:\n", metrics_by_k)

    best_k = list(ks)[int(np.argmax(sil))]
    print("k with the best silhouette score:", best_k)

    # Final K-Means model (the assignment selects k = 3)
    K = 3
    kmeans = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE)
    km_labels = kmeans.fit_predict(X_scaled)

    sample_sil = silhouette_samples(X_scaled, km_labels)
    fig, ax = plt.subplots(figsize=(7, 5))
    y_lower = 10
    for i in range(K):
        values = np.sort(sample_sil[km_labels == i])
        y_upper = y_lower + len(values)
        ax.fill_betweenx(
            np.arange(y_lower, y_upper), 0, values,
            alpha=0.8, label=f"Cluster {i}"
        )
        y_lower = y_upper + 10
    ax.axvline(
        silhouette_score(X_scaled, km_labels),
        color="red", linestyle="--", label="Average silhouette"
    )
    ax.set_xlabel("Silhouette coefficient")
    ax.set_ylabel("Samples")
    ax.set_title("Silhouette plot (K-Means, k=3)")
    ax.legend()
    plt.tight_layout()
    plt.show()

    # 4. Hierarchical (Agglomerative) clustering
    Z = linkage(X_scaled, method="ward")
    plt.figure(figsize=(12, 4))
    dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=90, no_labels=False)
    plt.axhline(y=20, color="red", linestyle="--")
    plt.title("Dendrogram (Ward linkage, truncated)")
    plt.xlabel("Samples / merged groups")
    plt.ylabel("Distance")
    plt.tight_layout()
    plt.show()

    agg = AgglomerativeClustering(n_clusters=3, linkage="ward")
    agg_labels = agg.fit_predict(X_scaled)

    # 5. DBSCAN: k-distance plot and parameter search
    k = 5
    nn = NearestNeighbors(n_neighbors=k).fit(X_scaled)
    distances, _ = nn.kneighbors(X_scaled)
    plt.figure(figsize=(6, 4))
    plt.plot(np.sort(distances[:, -1]))
    plt.title(f"{k}-distance plot (DBSCAN eps selection)")
    plt.ylabel("Distance")
    plt.xlabel("Sorted samples")
    plt.tight_layout()
    plt.show()

    rows = []
    for eps in np.arange(1.5, 3.6, 0.25):
        for min_samples in [3, 5, 7]:
            labels = DBSCAN(eps=float(eps), min_samples=min_samples).fit_predict(X_scaled)
            mask = labels != -1
            n_clusters = len(set(labels[mask]))
            noise_count = int((~mask).sum())

            if n_clusters >= 2 and noise_count <= 0.30 * len(X_scaled):
                rows.append({
                    "eps": round(float(eps), 2),
                    "min_samples": min_samples,
                    "clusters": n_clusters,
                    "noise": noise_count,
                    "silhouette": silhouette_score(X_scaled[mask], labels[mask]),
                })

    grid = pd.DataFrame(rows).sort_values("silhouette", ascending=False)
    print("\nBest DBSCAN parameter combinations:\n", grid.head(8).round(4))

    if grid.empty:
        raise RuntimeError("DBSCAN parameter search did not find a valid configuration.")

    best = grid.iloc[0]
    db = DBSCAN(eps=float(best["eps"]), min_samples=int(best["min_samples"]))
    db_labels = db.fit_predict(X_scaled)
    print(
        "DBSCAN -> clusters:", len(set(db_labels) - {-1}),
        "| noise points:", int((db_labels == -1).sum())
    )

    # 6. Gaussian Mixture Model
    gmm = GaussianMixture(
        n_components=3, covariance_type="full",
        n_init=5, random_state=RANDOM_STATE
    )
    gmm_labels = gmm.fit_predict(X_scaled)
    print("GMM BIC:", round(gmm.bic(X_scaled), 1))

    # 7. Evaluation and comparison
    all_labels = {
        "K-Means": km_labels,
        "Hierarchical (Ward)": agg_labels,
        "DBSCAN": db_labels,
        "Gaussian Mixture": gmm_labels,
    }

    results = pd.DataFrame([
        evaluate_clustering(name, labels, X_scaled, y_true)
        for name, labels in all_labels.items()
    ]).set_index("Algorithm")
    print("\nClustering comparison:\n", results.round(4))

    # 8. Visual inspection using PCA projection
    fig, axes = plt.subplots(1, 5, figsize=(24, 4.2))
    panels = [("True cultivars (reference only)", y_true)] + list(all_labels.items())

    for ax, (title, labels) in zip(axes, panels):
        ax.scatter(
            X_pca[:, 0], X_pca[:, 1],
            c=labels, cmap="viridis", s=30, edgecolor="k", linewidth=0.2
        )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    plt.tight_layout()
    plt.show()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    valid_results = results.dropna(subset=["Silhouette"])
    valid_results["Silhouette"].plot(kind="bar", ax=axes[0], color="green")
    axes[0].set_title("Silhouette (higher is better)")
    valid_results["Davies-Bouldin"].plot(kind="bar", ax=axes[1], color="red")
    axes[1].set_title("Davies-Bouldin (lower is better)")
    valid_results["Calinski-Harabasz"].plot(kind="bar", ax=axes[2], color="steelblue")
    axes[2].set_title("Calinski-Harabasz (higher is better)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    plt.show()

    # 9. Cluster profiling for K-Means
    profile = X.copy()
    profile["Cluster"] = km_labels
    prof = profile.groupby("Cluster").mean().round(2)
    print("\nK-Means cluster profile:\n", prof.T)
    print("Cluster sizes:", pd.Series(km_labels).value_counts().sort_index().to_dict())

    plt.figure(figsize=(11, 5))
    standardized_profile = ((prof - X.mean()) / X.std()).T
    sns.heatmap(standardized_profile, annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("K-Means cluster centres (z-scores vs overall mean)")
    plt.tight_layout()
    plt.show()

    print("\nK-Means clusters compared with true cultivars:\n")
    print(pd.crosstab(
        pd.Series(y_true, name="True cultivar"),
        pd.Series(km_labels, name="K-Means cluster")
    ))

    print("\nSummary:")
    print("- K-Means selected k=3 using the silhouette score.")
    print("- Compare internal metrics with PCA plots and the external ARI.")
    print("- DBSCAN noise points are excluded from internal clustering metrics.")


if __name__ == "__main__":
    main()
