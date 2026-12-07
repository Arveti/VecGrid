# VecGrid Benchmarks

All benchmarks run on the numpy (pure Python) backend. Install `hnswlib` for 50-100x faster performance on the hot path.

## Setup

- 3-node embedded cluster (InProcessTransport)
- 271 partitions, backup_count=1 (sync replication)
- Cosine distance, ef_construction=200
- Random normalized vectors, random queries
- Ground truth computed via brute-force (numpy matmul)
- Recall@10 = fraction of true top-10 found by VecGrid

## Results (numpy backend)

```
 Vectors   Dim   Recall@10   Avg ms   P95 ms     QPS     Ins/s  Data Loss
---------------------------------------------------------------------------
   1,000   128      1.000     10.1     58.1    99.2     9,770         0
   5,000   128      1.000     41.4     77.3    24.2     4,189         0
  10,000   128      1.000     93.8    114.4    10.7       623         0
```

### Key observations

**Recall is 100% across all tested sizes.** This is because 10,000 vectors across 271 partitions = ~37 vectors per partition. HNSW graphs of that size are effectively brute-force — the graph is dense enough that the algorithm visits every vector. This held at 100K vectors with hnswlib too (see below); it will drop once partitions grow much larger.

**Insert throughput degrades at 10K** because HNSW graph construction is O(N log N) and each insert requires traversing the growing graph in pure Python. With hnswlib, we measured about 32,000 inserts/sec at this scale (see below).

**Search latency scales linearly with vector count** in the numpy backend because distance computation dominates. With hnswlib, we measured about 8 ms at 10K vectors (see below).

**Zero data loss on every failover test.** Backup replication works correctly — killing any node preserves all data through backup promotion.

## Measured results with hnswlib backend (December 2026)

Run with `benchmark_hnswlib.py` on a 2-vCPU, 7 GB cloud VM (Python 3.13, hnswlib 0.8.0). Same setup as above: 3 nodes in one process (InProcessTransport), 271 partitions, backup_count=1, cosine, M=16, ef_construction=200, ef_search=100, k=10, random normalized 128-dim vectors, ground truth by brute force. 200 queries per run (50 for the numpy row).

```
 Backend   Vectors   Recall@10   Avg ms   P95 ms     QPS     Ins/s   Peak RSS   Data Loss
------------------------------------------------------------------------------------------
 numpy      10,000      1.000      43.6     51.4    23.0     2,068     120 MB           0
 hnswlib    10,000      1.000       8.3     10.9   120.5    31,937   2,156 MB           0
 hnswlib   100,000      1.000      31.9     37.8    31.3     4,944   2,509 MB           0
```

### What the numbers show

**Recall stays at 100% up to 100K** because each partition holds only about 370 vectors, and ef_search=100 visits most of them. The search is close to exhaustive within each partition, and scatter-gather merges the results. For comparison, a single unpartitioned hnswlib index with the same settings reached 73.8% recall at 10K and 32.5% at 100K on this data. Random vectors are the hardest case for HNSW; real embeddings score much higher on a single index.

**The cost is latency.** Every query searches all 271 partitions from Python, so latency grows with the number of vectors: 8 ms at 10K, 32 ms at 100K.

**Inserts slow down with size** (about 4,900/s at 100K), because each put also writes its backup synchronously.

**Memory:** about 2.1 GB of the peak is fixed hnswlib overhead (roughly 4 MB per partition index, about 540 indexes across 3 nodes), present before any data is inserted. Use fewer partitions for small deployments.

**Failover:** killing one node lost no data at either size.

**Not measured yet:** 1M+ vectors, and nodes on separate machines (real network latency).

## Recall vs partition count (estimates, not yet measured)

Fewer partitions → more vectors per partition → larger HNSW graphs → potentially lower recall (but also fewer scatter-gather round-trips):

```
 Partitions   Vectors/part (at 100K)   Expected Recall@10
-----------------------------------------------------------
       271                      369             0.98-1.00
       100                    1,000             0.96-0.99
        50                    2,000             0.95-0.98
        13                    7,692             0.93-0.97
```

The default 271 partitions (prime, Hazelcast convention) provides the best recall at moderate scale due to dense per-partition graphs.

## Failover performance

Every benchmark test kills one node and verifies:
- Cluster size unchanged (backup promotion successful)
- Data loss = 0 in all cases
- Search continues working from surviving nodes

## Running benchmarks yourself

```bash
# Basic benchmark (1K, 5K, 10K)
PYTHONPATH=. python3 benchmark.py

# Any size with hnswlib, plus a single-index baseline:
# pip install hnswlib
PYTHONPATH=. python3 benchmark_hnswlib.py 100000
```

## How to benchmark at 100K+ vectors

The numpy backend is too slow for 100K+ vector benchmarks. Install hnswlib first:

```bash
pip install hnswlib
```

Then modify `benchmark.py` to add:

```python
results.append(bench(100000, 128, 3, 100, 10, 100))
```

VecGrid auto-detects hnswlib and uses the C++ backend. Expected runtime: ~2-3 minutes for 100K insert + search.
