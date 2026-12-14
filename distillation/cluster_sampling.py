"""ORCAID §4.1 centroid/noise sampling, independent of the student model.

Source: https://arxiv.org/pdf/2607.07235, §4.1 and Appendix E, Table 24.
"""
from dataclasses import dataclass
import json
import time
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

PAPER_PRESETS = {
    'mountain_car': dict(source_steps=1000, n_clusters=4, n_samples=1000, sigma=.15),
    'pendulum': dict(source_steps=20000, n_clusters=15, n_samples=5000, sigma=.15),
    'lunar_lander': dict(source_steps=50000, n_clusters=30, n_samples=5000, sigma=.15),
    'inverted_pendulum': dict(source_steps=20000, n_clusters=25, n_samples=5000, sigma=.15),
    'inverted_double_pendulum': dict(source_steps=100000, n_clusters=100, n_samples=20000, sigma=.05),
    'reacher': dict(source_steps=100000, n_clusters=100, n_samples=20000, sigma=.05),
    'swimmer': dict(source_steps=100000, n_clusters=100, n_samples=20000, sigma=.15),
    'hopper': dict(source_steps=100000, n_clusters=400, n_samples=20000, sigma=.02),
    'halfcheetah': dict(source_steps=100000, n_clusters=6000, n_samples=40000, sigma=.01),
}


def _matrix(values):
    X = np.asarray(values, dtype=np.float64)
    if X.ndim != 2 or not all(X.shape) or not np.isfinite(X).all():
        raise ValueError('Expected a nonempty finite observation matrix')
    return X


@dataclass
class CentroidSampler:
    minimum: np.ndarray
    span: np.ndarray
    continuous: np.ndarray
    centroids: np.ndarray
    counts: np.ndarray
    metadata: dict

    @classmethod
    def fit(cls, observations, *, n_clusters=None, elbow_k=None, seed=0,
            binary_indices=(), n_init=10, max_iter=300):
        X = _matrix(observations)
        binary = tuple(binary_indices)
        if len(set(binary)) != len(binary) or any(i < 0 or i >= X.shape[1] for i in binary):
            raise ValueError('Invalid binary feature indices')
        if binary and not np.isin(X[:, binary], [0., 1.]).all():
            raise ValueError('Binary columns must contain only zero and one')
        if (n_clusters is None) == (elbow_k is None):
            raise ValueError('Supply either n_clusters or elbow_k, not both')
        if n_init < 1 or max_iter < 1:
            raise ValueError('K-means budgets must be positive')
        minimum, span = X.min(axis=0), np.ptp(X, axis=0)
        continuous = np.ones(X.shape[1], dtype=bool)
        continuous[list(binary)] = False
        # Binary columns remain in their original 0/1 coordinates.
        minimum[list(binary)], span[list(binary)] = 0., 1.
        Z = (X - minimum) / np.where(span > 0, span, 1.)
        ks = [int(n_clusters)] if n_clusters is not None else sorted(set(map(int, elbow_k)))
        if not ks or min(ks) < 1 or max(ks) > len(np.unique(Z, axis=0)):
            raise ValueError('Cluster counts must be between 1 and the number of distinct observations')
        if elbow_k is not None and len(ks) < 3:
            raise ValueError('Elbow selection needs at least three distinct candidate counts')
        models, inertias = [], []
        # Bound CPU thread use; clustering must not monopolize other experiments.
        with threadpool_limits(limits=1):
            for k in ks:
                model = KMeans(n_clusters=k, random_state=seed, n_init=n_init,
                               max_iter=max_iter, algorithm='lloyd').fit(Z)
                models.append(model)
                inertias.append(float(model.inertia_))
        chosen = 0
        if elbow_k is not None:
            gap = inertias[0] - inertias[-1]
            if gap <= np.finfo(float).eps:
                raise ValueError('No identifiable elbow; specify a cluster count explicitly')
            x = (np.asarray(ks) - ks[0]) / (ks[-1] - ks[0])
            y = (np.asarray(inertias) - inertias[-1]) / gap
            distance = 1 - x - y
            chosen = int(np.argmax(distance))
            if chosen in (0, len(ks)-1) or distance[chosen] <= 0:
                raise ValueError('No identifiable interior elbow; specify a cluster count explicitly')
        model = models[chosen]
        centers = model.cluster_centers_.copy()
        counts = np.bincount(model.labels_, minlength=len(centers))
        if (counts == 0).any():
            raise ValueError('K-means produced empty clusters; reduce the cluster count')
        if binary:
            for i, center in enumerate(centers):
                members = Z[model.labels_ == i]
                nearest = members[np.argmin(np.square(members-center).sum(axis=1))]
                centers[i, list(binary)] = nearest[list(binary)]
        return cls(minimum, span, continuous, centers, counts, dict(
            strategy='orcaid_centroid_noise', source='https://arxiv.org/pdf/2607.07235',
            source_rows=len(X), seed=int(seed), n_clusters=len(centers),
            candidate_k=ks, candidate_inertia=inertias, selected_k=ks[chosen],
            n_init=n_init, max_iter=max_iter, binary_indices=list(binary),
            scaling='empirical min-max; constant features fixed',
            discrete_projection='nearest member pattern',
            elbow_method='maximum normalized chord distance' if elbow_k is not None else None))

    def sample(self, n_samples, *, sigma, seed=0, clip=False):
        if n_samples < 1 or not np.isfinite(sigma) or sigma < 0:
            raise ValueError('Positive sample count and finite nonnegative sigma required')
        rng = np.random.default_rng(seed)
        ids = rng.integers(len(self.centroids), size=n_samples)
        Z = self.centroids[ids].copy()
        noisy = self.continuous & (self.span > 0)
        Z[:, noisy] += rng.normal(0., sigma, size=(n_samples, int(noisy.sum())))
        if clip:
            Z[:, noisy] = np.clip(Z[:, noisy], 0., 1.)
        X = Z * self.span + self.minimum
        if not np.isfinite(X).all():
            raise ValueError('Nonfinite augmented observations')
        return X.astype(np.float32), ids

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, minimum=self.minimum, span=self.span,
            continuous=self.continuous, centroids=self.centroids, counts=self.counts,
            metadata_json=json.dumps(self.metadata, sort_keys=True))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(*(data[k].copy() for k in ('minimum','span','continuous','centroids','counts')),
                       metadata=json.loads(str(data['metadata_json'])))


def resample_and_label(observations, teacher, *, n_samples, sigma, seed=0,
                       n_clusters=None, elbow_k=None, binary_indices=(), clip=False,
                       label_batch_size=1024, n_init=10, max_iter=300):
    """Return raw observations, fresh teacher labels, sampler and chosen IDs.

    `teacher` receives a batch of raw observations and returns a 2-D action
    array. Fit only on training observations; held-out rows must not enter this
    function. Q-DAgger callers should compute new weights on the returned rows.
    Synthetic observations are policy queries, never simulator reset states.
    """
    if label_batch_size < 1:
        raise ValueError('Label batch size must be positive')
    started = time.perf_counter()
    sampler = CentroidSampler.fit(observations, n_clusters=n_clusters, elbow_k=elbow_k,
        seed=seed, binary_indices=binary_indices, n_init=n_init, max_iter=max_iter)
    clustering_seconds = time.perf_counter() - started
    started = time.perf_counter()
    X, ids = sampler.sample(n_samples, sigma=sigma, seed=seed, clip=clip)
    sampling_seconds = time.perf_counter() - started
    started = time.perf_counter()
    batches = []
    for start in range(0, len(X), label_batch_size):
        batch = np.asarray(teacher(X[start:start+label_batch_size]))
        if batch.ndim != 2 or len(batch) != min(label_batch_size, len(X)-start) or not np.isfinite(batch).all():
            raise ValueError('Teacher must return finite batched action vectors')
        batches.append(batch)
    y = np.concatenate(batches).astype(np.float32)
    sampler.metadata['timings'] = dict(clustering_seconds=clustering_seconds,
        sampling_seconds=sampling_seconds, teacher_labelling_seconds=time.perf_counter()-started)
    sampler.metadata.update(n_samples=n_samples, sigma=float(sigma), sigma_convention='standard deviation in normalized coordinates',
        clip=bool(clip), sample_seed=int(seed), label_batch_size=label_batch_size,
        centroid_sampling='uniform, independent of cluster occupancy')
    return X, y, sampler, ids
