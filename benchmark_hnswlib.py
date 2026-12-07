"""Measured VecGrid benchmark (hnswlib backend), same setup as BENCHMARKS.md.

Runs a 3-node in-process cluster, measures insert rate, Recall@10 against brute-force
ground truth, search latency, peak memory and failover, and compares recall with a
single unpartitioned hnswlib index using the same settings.

Usage: python3 benchmark_hnswlib.py <n_vectors> [n_queries]
"""
import os
import resource
import sys
import time

import numpy as np

n_vec = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
n_q = int(sys.argv[2]) if len(sys.argv) > 2 else 200
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hnswlib  # noqa: E402
from vecgrid import InProcessTransport, VecGrid  # noqa: E402
from vecgrid.hnsw import get_backend_name  # noqa: E402

DIM, NODES, K, EF_SEARCH, EF_CONS, M = 128, 3, 10, 100, 200, 16


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


rng = np.random.default_rng(42)
vecs = rng.standard_normal((n_vec, DIM), dtype=np.float32)
vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
qs = rng.standard_normal((n_q, DIM), dtype=np.float32)
qs /= np.linalg.norm(qs, axis=1, keepdims=True)

# Exact top-k by brute force (cosine on normalized vectors = dot product)
gt = np.argsort(-(qs @ vecs.T), axis=1)[:, :K]

InProcessTransport.reset()
t0 = time.time()
nodes = [VecGrid(f"n-{i}", dim=DIM, num_partitions=271, backup_count=1,
                 hnsw_config={"ef_construction": EF_CONS, "ef_search": EF_SEARCH}).start()
         for i in range(NODES)]
start_s = time.time() - t0
rss_empty = rss_mb()

t0 = time.time()
for i in range(n_vec):
    nodes[i % NODES].put(f"v-{i}", vecs[i])
ins_s = time.time() - t0

primary = sum(n.local_size() for n in nodes)
backup = sum(n.local_backup_size() for n in nodes)

lat, hits = [], 0
for qi, q in enumerate(qs):
    t = time.perf_counter()
    res = nodes[0].search(q, k=K)
    lat.append((time.perf_counter() - t) * 1000)
    got = {int(r.vector_id[2:]) for r in res}
    hits += len(got & set(gt[qi].tolist()))
recall = hits / (n_q * K)
rss_loaded = rss_mb()

killed = nodes[1].local_size()
nodes[1].stop()
time.sleep(1.0)
after = nodes[0].cluster_size()
for n in [nodes[0]] + nodes[2:]:
    n.stop()

# Baseline: one unpartitioned hnswlib index, same M / ef settings
base = hnswlib.Index(space="cosine", dim=DIM)
base.init_index(max_elements=n_vec, M=M, ef_construction=EF_CONS)
base.add_items(vecs, np.arange(n_vec))
base.set_ef(EF_SEARCH)
labels, _ = base.knn_query(qs, k=K)
base_recall = np.mean([len(set(labels[i]) & set(gt[i])) / K for i in range(n_q)])

print(f"backend={get_backend_name()} vectors={n_vec:,} dim={DIM} nodes={NODES} "
      f"partitions=271 backup=1 k={K} ef_search={EF_SEARCH} ef_construction={EF_CONS} M={M} queries={n_q}")
print(f"start_s={start_s:.2f} insert_s={ins_s:.1f} insert_per_s={n_vec/ins_s:,.0f}")
print(f"primary={primary:,} backup={backup:,}")
print(f"recall@10={recall:.4f} single_index_recall@10={base_recall:.4f}")
print(f"latency_ms avg={np.mean(lat):.2f} p50={np.median(lat):.2f} p95={np.percentile(lat,95):.2f} "
      f"qps={n_q/(sum(lat)/1000):.1f}")
print(f"failover killed_primary={killed:,} remaining={after:,} loss={primary-after}")
print(f"peak_rss_mb empty_cluster={rss_empty:.0f} after_load={rss_loaded:.0f}")
