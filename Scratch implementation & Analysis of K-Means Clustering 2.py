import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
import seaborn as sns

class KMeansScratch:
    def __init__(self, k=3, max_iters=100, tol=1e-4, init_method='kmeans++', random_state=None):
        """
        Initialize K-Means clustering algorithm from scratch
        
        Parameters:
        - k: number of clusters
        - max_iters: maximum number of iterations
        - tol: tolerance for convergence
        - init_method: initialization method ('kmeans++' or 'random')
        - random_state: random seed for reproducibility
        """
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.init_method = init_method
        self.random_state = random_state
        self.centroids = None
        self.labels = None
        self.inertia_ = None
        self.n_iter_ = 0
        
    def _initialize_centroids_kmeans_plus(self, X):
        """K-Means++ initialization for better centroid starting positions"""
        np.random.seed(self.random_state)
        n_samples, n_features = X.shape
        
        # First centroid: choose randomly
        centroids = [X[np.random.randint(n_samples)]]
        
        # For remaining k-1 centroids
        for _ in range(1, self.k):
            # Calculate distances from each point to nearest centroid
            distances = np.array([min([np.linalg.norm(x - c) for c in centroids]) for x in X])
            
            # Probability proportional to distance squared
            probabilities = distances ** 2
            probabilities /= probabilities.sum()
            
            # Choose next centroid using weighted probability
            cumulative_probs = probabilities.cumsum()
            r = np.random.rand()
            for j, p in enumerate(cumulative_probs):
                if r < p:
                    centroids.append(X[j])
                    break
        
        return np.array(centroids)
    
    def _initialize_centroids_random(self, X):
        """Random centroid initialization"""
        np.random.seed(self.random_state)
        n_samples = X.shape[0]
        random_indices = np.random.choice(n_samples, self.k, replace=False)
        return X[random_indices]
    
    def _compute_euclidean_distance(self, X, centroids):
        """Compute Euclidean distance between points and centroids"""
        n_samples = X.shape[0]
        distances = np.zeros((n_samples, self.k))
        
        for i in range(self.k):
            # Vectorized Euclidean distance calculation
            distances[:, i] = np.sqrt(np.sum((X - centroids[i]) ** 2, axis=1))
            
        return distances
    
    def _assign_clusters(self, distances):
        """Assign points to nearest cluster based on minimum distance"""
        return np.argmin(distances, axis=1)
    
    def _update_centroids(self, X, labels):
        """Update centroids as mean of assigned points"""
        new_centroids = np.zeros((self.k, X.shape[1]))
        for i in range(self.k):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                new_centroids[i] = cluster_points.mean(axis=0)
            else:
                # Handle empty clusters by reinitializing randomly
                new_centroids[i] = X[np.random.randint(X.shape[0])]
        return new_centroids
    
    def _compute_inertia(self, X, labels, centroids):
        """Compute within-cluster sum of squares (WCSS)"""
        inertia = 0
        for i in range(self.k):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                inertia += np.sum(np.linalg.norm(cluster_points - centroids[i], axis=1) ** 2)
        return inertia
    
    def fit(self, X):
        """Fit K-Means to the data"""
        # Validate input
        X = np.array(X)
        if len(X.shape) != 2:
            raise ValueError("X must be a 2D array")
        
        # Initialize centroids based on chosen method
        if self.init_method == 'kmeans++':
            self.centroids = self._initialize_centroids_kmeans_plus(X)
        else:
            self.centroids = self._initialize_centroids_random(X)
        
        # Main K-Means algorithm
        for iteration in range(self.max_iters):
            self.n_iter_ = iteration + 1
            
            # Compute distances and assign clusters
            distances = self._compute_euclidean_distance(X, self.centroids)
            labels = self._assign_clusters(distances)
            
            # Update centroids
            new_centroids = self._update_centroids(X, labels)
            
            # Check for convergence
            centroid_shift = np.linalg.norm(new_centroids - self.centroids, axis=1).max()
            
            self.centroids = new_centroids
            self.labels = labels
            
            if centroid_shift < self.tol:
                print(f"Converged after {iteration + 1} iterations")
                break
        
        # Compute final inertia
        self.inertia_ = self._compute_inertia(X, self.labels, self.centroids)
        
        return self
    
    def predict(self, X):
        """Predict cluster labels for new data"""
        distances = self._compute_euclidean_distance(X, self.centroids)
        return self._assign_clusters(distances)

def generate_synthetic_dataset():
    """
    Generate synthetic 2D dataset with 4 distinct, non-linearly separable clusters
    using multivariate normal distributions with carefully chosen parameters
    """
    np.random.seed(42)
    n_samples = 300
    n_clusters = 4
    
    # Define cluster parameters (means and covariances) to create complex, overlapping clusters
    cluster_params = [
        # Cluster 0: Compact, circular
        {'mean': [2, 2], 'cov': [[0.3, 0.1], [0.1, 0.3]], 'n': 75},
        # Cluster 1: Elliptical, rotated
        {'mean': [5, 5], 'cov': [[1.0, 0.8], [0.8, 0.5]], 'n': 75},
        # Cluster 2: Spread out, diagonal orientation
        {'mean': [8, 2], 'cov': [[0.6, 0.5], [0.5, 0.9]], 'n': 75},
        # Cluster 3: Elongated, horizontal
        {'mean': [6, 8], 'cov': [[1.2, 0.2], [0.2, 0.4]], 'n': 75}
    ]
    
    # Generate data for each cluster
    clusters = []
    true_labels = []
    
    for cluster_id, params in enumerate(cluster_params):
        cluster_data = np.random.multivariate_normal(
            params['mean'], 
            params['cov'], 
            params['n']
        )
        clusters.append(cluster_data)
        true_labels.extend([cluster_id] * params['n'])
    
    # Combine all clusters
    X = np.vstack(clusters)
    true_labels = np.array(true_labels)
    
    return X, true_labels

def elbow_method(X, k_range=range(1, 11)):
    """
    Implement Elbow Method to find optimal number of clusters
    Returns WCSS values for each k
    """
    wcss_values = []
    
    for k in k_range:
        kmeans = KMeansScratch(k=k, random_state=42)
        kmeans.fit(X)
        wcss_values.append(kmeans.inertia_)
        print(f"k={k}: WCSS = {kmeans.inertia_:.2f}")
    
    return wcss_values

def silhouette_score_scratch(X, labels):
    """
    Calculate silhouette score from scratch
    Silhouette score measures how similar an object is to its own cluster compared to other clusters
    """
    n_samples = X.shape[0]
    n_clusters = len(np.unique(labels))
    
    # Handle edge cases
    if n_clusters <= 1 or n_clusters >= n_samples:
        return -1
    
    # Calculate pairwise distances
    distances = cdist(X, X, metric='euclidean')
    
    silhouette_scores = []
    
    for i in range(n_samples):
        current_cluster = labels[i]
        
        # Calculate a(i): mean distance to other points in same cluster
        same_cluster_indices = np.where(labels == current_cluster)[0]
        same_cluster_indices = same_cluster_indices[same_cluster_indices != i]  # Exclude self
        
        if len(same_cluster_indices) == 0:
            a_i = 0
        else:
            a_i = np.mean(distances[i, same_cluster_indices])
        
        # Calculate b(i): smallest mean distance to points in other clusters
        b_i = float('inf')
        for cluster_id in range(n_clusters):
            if cluster_id != current_cluster:
                other_cluster_indices = np.where(labels == cluster_id)[0]
                if len(other_cluster_indices) > 0:
                    mean_distance = np.mean(distances[i, other_cluster_indices])
                    b_i = min(b_i, mean_distance)
        
        # If a cluster has only one point, silhouette score is 0
        if len(same_cluster_indices) == 0:
            s_i = 0
        else:
            s_i = (b_i - a_i) / max(a_i, b_i)
        
        silhouette_scores.append(s_i)
    
    return np.mean(silhouette_scores)

def plot_elbow_method(k_range, wcss_values):
    """Plot the elbow curve for WCSS vs number of clusters"""
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, wcss_values, 'bo-', linewidth=2, markersize=8, markerfacecolor='red')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Within-Cluster Sum of Squares (WCSS)')
    plt.title('Elbow Method for Optimal K')
    plt.grid(True, alpha=0.3)
    
    # Highlight the elbow point (typically where the curve bends)
    elbow_k = 4  # Based on our knowledge of the true clusters
    plt.axvline(x=elbow_k, color='red', linestyle='--', alpha=0.7, label=f'Suggested K={elbow_k}')
    plt.legend()
    plt.show()

def plot_clustering_results(X, labels, centroids, k, wcss, silhouette):
    """Visualize the final clustered data with centroids"""
    plt.figure(figsize=(12, 5))
    
    # Plot 1: Clustered data with centroids
    plt.subplot(1, 2, 1)
    scatter = plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', alpha=0.7, s=50)
    plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=200, 
                linewidths=2, edgecolors='black', label='Centroids')
    plt.colorbar(scatter, label='Cluster')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title(f'K-Means Clustering (K={k})\nWCSS: {wcss:.2f}, Silhouette: {silhouette:.3f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: True cluster structure (for comparison)
    plt.subplot(1, 2, 2)
    plt.scatter(X[:, 0], X[:, 1], c=true_labels, cmap='viridis', alpha=0.7, s=50)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('True Cluster Structure')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def analyze_clusters(X, labels, centroids):
    """Provide textual interpretation of the resulting clusters"""
    print("\n" + "="*60)
    print("CLUSTER ANALYSIS AND INTERPRETATION")
    print("="*60)
    
    unique_labels, counts = np.unique(labels, return_counts=True)
    
    for cluster_id in unique_labels:
        cluster_points = X[labels == cluster_id]
        centroid = centroids[cluster_id]
        
        print(f"\n--- Cluster {cluster_id} ---")
        print(f"Number of points: {counts[cluster_id]}")
        print(f"Centroid position: [{centroid[0]:.2f}, {centroid[1]:.2f}]")
        
        # Calculate cluster statistics
        cluster_std = cluster_points.std(axis=0)
        cluster_range_x = [cluster_points[:, 0].min(), cluster_points[:, 0].max()]
        cluster_range_y = [cluster_points[:, 1].min(), cluster_points[:, 1].max()]
        
        print(f"Standard deviation: [{cluster_std[0]:.2f}, {cluster_std[1]:.2f}]")
        print(f"Feature 1 range: [{cluster_range_x[0]:.2f}, {cluster_range_x[1]:.2f}]")
        print(f"Feature 2 range: [{cluster_range_y[0]:.2f}, {cluster_range_y[1]:.2f}]")
        
        # Interpret cluster characteristics
        if cluster_std[0] < 0.5 and cluster_std[1] < 0.5:
            compactness = "Highly compact"
        elif cluster_std[0] < 1.0 and cluster_std[1] < 1.0:
            compactness = "Moderately compact"
        else:
            compactness = "Spread out"
        
        shape_ratio = cluster_std[0] / cluster_std[1] if cluster_std[1] != 0 else 1
        if shape_ratio > 1.5:
            shape = "Horizontally elongated"
        elif shape_ratio < 0.67:
            shape = "Vertically elongated"
        else:
            shape = "Roughly spherical"
        
        print(f"Characteristics: {compactness}, {shape}")

# Main execution
if __name__ == "__main__":
    print("K-MEANS CLUSTERING FROM SCRATCH - COMPLETE IMPLEMENTATION")
    print("=" * 65)
    
    # Step 1: Generate synthetic dataset
    print("\nSTEP 1: Generating synthetic 2D dataset...")
    X, true_labels = generate_synthetic_dataset()
    print(f"Dataset shape: {X.shape}")
    print(f"True number of clusters: {len(np.unique(true_labels))}")
    
    # Step 2: Implement and apply Elbow Method
    print("\nSTEP 2: Applying Elbow Method (K=1 to 10)...")
    k_range = range(1, 11)
    wcss_values = elbow_method(X, k_range)
    
    # Plot elbow method
    plot_elbow_method(k_range, wcss_values)
    
    # Step 3: Determine optimal K and run K-Means
    optimal_k = 4  # Based on elbow method and true cluster knowledge
    print(f"\nSTEP 3: Running K-Means with optimal K={optimal_k}...")
    
    kmeans = KMeansScratch(k=optimal_k, random_state=42)
    kmeans.fit(X)
    
    # Calculate silhouette score
    silhouette = silhouette_score_scratch(X, kmeans.labels)
    
    print(f"\nK-Means Results:")
    print(f"Optimal K: {optimal_k}")
    print(f"Final WCSS: {kmeans.inertia_:.2f}")
    print(f"Silhouette Score: {silhouette:.3f}")
    print(f"Number of iterations: {kmeans.n_iter_}")
    
    # Step 4: Visualize and interpret results
    print("\nSTEP 4: Visualizing results and cluster interpretation...")
    plot_clustering_results(X, kmeans.labels, kmeans.centroids, optimal_k, 
                          kmeans.inertia_, silhouette)
    
    # Cluster analysis and interpretation
    analyze_clusters(X, kmeans.labels, kmeans.centroids)
    
    # Additional validation
    print(f"\nADDITIONAL VALIDATION:")
    print(f"Cluster distribution: {np.unique(kmeans.labels, return_counts=True)[1]}")
    print(f"True cluster distribution: {np.unique(true_labels, return_counts=True)[1]}")
