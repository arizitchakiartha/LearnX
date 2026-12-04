"""Clustering and low-dimensional visualization for numeric feature matrices."""
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


def cluster(X,method="kmeans",k=3):
    preprocess=make_pipeline(SimpleImputer(strategy="median"),StandardScaler())
    Z=preprocess.fit_transform(X)
    models={"kmeans":KMeans(n_clusters=k,n_init=10,random_state=42),"dbscan":DBSCAN(eps=.5,min_samples=5),"hierarchical":AgglomerativeClustering(n_clusters=k)}
    labels=models[method].fit_predict(Z); keep=labels!=-1
    n=len(set(labels[keep])); score=silhouette_score(Z[keep],labels[keep]) if 1<n<keep.sum() else None
    return labels,score


def embed(X,method="pca"):
    Z=make_pipeline(SimpleImputer(strategy="median"),StandardScaler()).fit_transform(X)
    if method=="pca": return PCA(n_components=2).fit_transform(Z)
    if method=="tsne": return TSNE(n_components=2,perplexity=min(30,len(Z)-1),random_state=42).fit_transform(Z)
    if method=="umap":
        from umap import UMAP
        return UMAP(n_components=2,random_state=42).fit_transform(Z)
    raise ValueError("Unknown embedding")
