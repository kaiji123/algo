import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import SpectralClustering, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import pairwise_distances
from sklearn.utils.extmath import randomized_svd
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import Isomap

def generate_synthetic_data(n_samples=300, noise=0.1, random_state=42):
    """Generate synthetic data for clustering."""
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    return X

def apply_spectral_clustering(X, n_clusters=2, affinity='nearest_neighbors', random_state=42):
    """Apply Spectral Clustering (Ng-Jordan-Weiss method)."""
    spectral = SpectralClustering(n_clusters=n_clusters, affinity=affinity, random_state=random_state)
    return spectral.fit_predict(X)

def plot_clustering_result(X, labels, title="Spectral Clustering Results"):
    """Plot the clustering result."""
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis')
    plt.title(title)
    plt.show()

def blockbuster_spectral_clustering(X, n_clusters=2, n_components=10, k_neighbors=10):
    """Blockbuster Spectral Clustering using Nystrom approximation for eigenvector calculation."""
    # Compute the pairwise distance matrix
    distances = pairwise_distances(X, metric='euclidean')
    
    # Construct the similarity matrix using a Gaussian kernel (RBF)
    similarity_matrix = np.exp(-distances ** 2 / (2.0 * np.var(distances)))
    
    # Apply Nystrom approximation (randomized SVD)
    random_idx = np.random.choice(X.shape[0], k_neighbors, replace=False)
    C = similarity_matrix[random_idx, :]
    C = C[:, random_idx]  # Submatrix of the similarity matrix
    
    # Use SVD to approximate the eigenvectors
    U, S, _ = randomized_svd(C, n_components=n_components)
    
    # Compute the approximate eigenvectors of the Laplacian
    low_dim_repr = U / np.linalg.norm(U, axis=1, keepdims=True)
    
    # Perform K-means clustering on the low-dimensional representation
    spectral_clustering = SpectralClustering(n_clusters=n_clusters, affinity='precomputed', n_init=100)
    return spectral_clustering.fit_predict(low_dim_repr)

def sponge_spectral_clustering(X, n_clusters=2, n_neighbors=10):
    """Apply SPONGE-like Spectral Clustering (Non-linear Embedding + K-means)."""
    # Compute the pairwise distance matrix
    distances = pairwise_distances(X)

    # Apply Isomap for non-linear dimensionality reduction (embedding)
    isomap = Isomap(n_neighbors=n_neighbors, n_components=2)
    X_embedded = isomap.fit_transform(X)

    # Perform K-means clustering on the embedded data
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    return kmeans.fit_predict(X_embedded)

def correlation_based_spectral_clustering(X, n_clusters=3):
    """Perform Correlation-Based Spectral Clustering on the given data."""
    # Standardize the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Compute the correlation matrix
    correlation_matrix = np.corrcoef(X_scaled.T)

    # Construct the similarity matrix (using the correlation matrix)
    similarity_matrix = correlation_matrix

    # Compute the degree matrix D
    D = np.diag(similarity_matrix.sum(axis=1))

    # Compute the graph Laplacian L
    L = D - similarity_matrix

    # Compute the eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(L)

    # Select the eigenvectors corresponding to the smallest eigenvalues
    X_reduced = eigenvectors[:, :n_clusters]

    # Perform K-means clustering on the eigenvectors
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(X_reduced)

    # Plot the results
    plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels, cmap='viridis')
    plt.title('Correlation-Based Spectral Clustering')
    plt.show()

    return labels

# Example usage for each clustering method:
if __name__ == "__main__":
    # Generate synthetic data
    X = generate_synthetic_data()

    # 1. Apply Spectral Clustering (Ng-Jordan-Weiss method)
    labels_ng_jordan = apply_spectral_clustering(X, n_clusters=2)
    plot_clustering_result(X, labels_ng_jordan, "Spectral Clustering (Ng-Jordan-Weiss Method)")

    # 2. Apply Blockbuster Spectral Clustering
    labels_blockbuster = blockbuster_spectral_clustering(X, n_clusters=2)
    plot_clustering_result(X, labels_blockbuster, "Blockbuster Spectral Clustering")

    # 3. Apply SPONGE-Like Spectral Clustering
    labels_sponge = sponge_spectral_clustering(X, n_clusters=2)
    plot_clustering_result(X, labels_sponge, "SPONGE-Like Spectral Clustering")

    # 4. Apply Correlation-Based Spectral Clustering
    labels_correlation = correlation_based_spectral_clustering(X, n_clusters=3)
