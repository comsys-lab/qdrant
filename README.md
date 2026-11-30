# Bauhaus: Restructuring Vector Database for LLM Retrieval on CXL-Based Tiered Memory

Bauhaus is a software-based memory management technique for retrieval-augmented generation (RAG) workloads on Compute Express Link (CXL)-based tiered memory systems. Bauhaus monitors memory accesses at embedding vector granularity and reorders frequently accessed vectors into contiguous memory pages to improve host memory utilization.

This repository contains the vector database component of Bauhaus, based on **Qdrant 1.12.6**. The modified Qdrant server receives reordering pairs, swaps vector positions and ID mappings, and rebuilds Hierarchical Navigable Small World (HNSW) indexes after reordering.

## Motivation

HNSW traversal produces irregular memory accesses, while a small subset of embedding vectors receives a large share of accesses. Hot and cold vectors often share the same memory page. Page-level promotion therefore consumes host memory with cold data while other hot vectors remain in the slower CXL tier.

Bauhaus combines embedding-aware monitoring with data reordering. The kernel maps sampled virtual addresses to individual vectors using Virtual Memory Area (VMA) metadata and generates swap pairs that move hot vectors into a contiguous **hot zone**. The modified vector database applies these pairs, increasing hot-vector density within pages and improving the effectiveness of memory tiering.

Bauhaus builds on the Heterogeneous Memory Software Development Kit (HMSDK). The paper reports 42.0% higher throughput than the baseline and 15.8% higher throughput than HMSDK on the evaluated CXL platform. These results describe the complete Bauhaus system.

## Architecture

| Component | Location | Responsibility |
|---|---|---|
| **PEBS sampler** | Kernel space | Uses Processor Event-Based Sampling (PEBS) and VMA metadata to maintain per-vector access counts and a histogram. |
| **Reordering pair generator** | Kernel space | Pairs hot vectors outside the hot zone with cold vectors inside it. |
| **Reordering Agent** | User space | Reads pairs from `/proc/reorder_info` and submits them to Qdrant. |
| **Reordering module** | This Qdrant fork | Resolves addresses, swaps vector positions and ID mappings, and exposes an API for HNSW rebuilding. |

The kernel and Agent source is maintained in [comsys-lab/HMSDK_CXL_Private](https://github.com/comsys-lab/HMSDK_CXL_Private). Access to that repository is required to use the complete system.

## Requirements

- A Linux environment and a Rust toolchain compatible with the repository's `Cargo.lock`. `Cargo.toml` declares Rust 1.77 as the minimum version.
- Native build tools, including a C/C++ compiler, Clang/libclang, CMake, pkg-config, and the Protocol Buffers compiler.
- The modified Bauhaus kernel and Reordering Agent for access-driven reordering.
- A collection using the chunked vector storage recognized by the kernel and this fork's address resolver.

The address resolver implements paths for FP32 and UINT8 appendable mmap storage and FP32 appendable in-RAM storage. The kernel's file-based Qdrant mapping path requires compatible mapped chunk files.

For the kernel checkout documented alongside this fork, the Qdrant monitoring path assumes **384-dimensional FP32 vectors (1,536 bytes each)**. Change the kernel's vector-size setting before using a different dimension or datatype.

## Build and Run

Clone this fork and build the server:

```bash
git clone https://github.com/comsys-lab/qdrant.git
cd qdrant
cargo build --release --locked --bin qdrant
```

Run from the repository root:

```bash
./target/release/qdrant --config-path config/config.yaml
```

The default configuration stores data in `./storage` and exposes the HTTP API on port `6333`.

Check that the server responds:

```bash
curl --fail-with-body http://localhost:6333/collections
```

Use the server built from this fork. The standard Qdrant image and client-local in-memory mode do not include the Bauhaus HTTP endpoints.

The build commands above are source build instructions; this checkout has not yet been validated through a fresh build and end-to-end reproduction in the current session.

## Use Bauhaus with Qdrant

### 1. Prepare the Collection

Create a collection, load embedding vectors, and allow indexing and optimization to finish before monitoring. See the bundled [Qdrant Quick Start](docs/QUICK_START.md) for standard collection and point operations.

For the accompanying kernel's current configuration, use 384-dimensional FP32 vectors and a storage layout exposing files matching:

```text
segments/<segment-id>/vector_storage/vectors/chunk_
```

The included Agent targets the collection `wiki_passages` at `http://localhost:6333`. Update `POST_URL` and `REBUILD_URL` in `pebs_userspace/reordering_agent.c` and rebuild the Agent if your collection or endpoint differs.

### 2. Collect Access Information

Follow the kernel repository's README to boot the modified kernel, identify the Qdrant PID and cgroup, and run the monitoring control sequence:

1. Start history collection with `pebs_userspace start`.
2. Run the history collection workload.
3. Switch phases with `pebs_userspace history_end`.
4. Run the access-counting workload.
5. Generate swap pairs with `pebs_userspace reordering_data`.

This sequence reflects the current kernel checkout, which retains history-based prediction code. The `history_end` transition is needed before that checkout updates the hotness counters used for pair generation.

Each kernel output line contains:

```text
base=0x..., hot=0x..., cold=0x...
```

These are virtual addresses in the monitored Qdrant process. Keep the process and its vector mappings stable between monitoring and reordering. Restarting Qdrant or rebuilding its segments can invalidate the addresses.

### 3. Apply Reordering Offline

Pause query and update workloads and ensure background operations do not replace the monitored segments during reordering.

Run the Reordering Agent from the kernel repository:

```bash
cd /path/to/HMSDK_CXL_Private/pebs_userspace
./reordering_agent
```

The Agent submits each pair to the reordering endpoint, then requests HNSW rebuilding. A swap request does not rebuild HNSW by itself.

### 4. Resume the Workload

Inspect the Agent and server logs and confirm that all intended swaps and HNSW rebuilding completed successfully before resuming queries or updates. Stop monitoring using the kernel control tool when the monitoring session is finished.

## Bauhaus HTTP APIs

### Reorder a Vector Pair

```text
POST /collections/{name}/segments/reorder
```

All four request fields are **hexadecimal strings** representing virtual addresses:

| Field | Meaning |
|---|---|
| `base_a` | VMA base address for vector A |
| `index_a` | Virtual address of vector A, despite the field name |
| `base_b` | VMA base address for vector B |
| `index_b` | Virtual address of vector B, despite the field name |

For a kernel output pair, set `base_a` and `base_b` to `base`, `index_a` to `hot`, and `index_b` to `cold`.

The following example requires replacing the address placeholders with actual kernel output:

```bash
curl --fail-with-body -X POST \
  http://localhost:6333/collections/wiki_passages/segments/reorder \
  -H 'Content-Type: application/json' \
  -d '{
    "base_a": "0x<VMA_BASE>",
    "index_a": "0x<HOT_VECTOR_ADDRESS>",
    "base_b": "0x<VMA_BASE>",
    "index_b": "0x<COLD_VECTOR_ADDRESS>"
  }'
```

The server resolves the addresses to internal vector offsets and requires both vectors to belong to the same segment. It then applies ID-tracker and vector-storage swaps. Successful requests return a Qdrant response with `status: "ok"` and `result: 1`.

### Rebuild HNSW Graphs

```text
POST /collections/{name}/segments/rebuild_graphs
```

After all intended swap requests complete:

```bash
curl --fail-with-body -X POST \
  http://localhost:6333/collections/wiki_passages/segments/rebuild_graphs
```

The endpoint iterates through local segments and invokes graph rebuilding. The current segment implementation rebuilds the first vector field when its index is HNSW. The response result counts processed segments, including segments where rebuilding may have been skipped; inspect server logs to confirm the actual rebuilds.

These endpoints operate on local shards. Distributed reordering across remote replicas is not implemented by this request path.

## Source Map

| File | Bauhaus functionality |
|---|---|
| `src/actix/api/reorder.rs` | Reordering and rebuild HTTP endpoints; hexadecimal address parsing |
| `src/actix/mod.rs` | Registration of the Bauhaus endpoints |
| `lib/storage/src/dispatcher.rs` | Collection/shard lookup and dispatch of reorder and rebuild operations |
| `lib/collection/src/collection_manager/holders/segment_holder.rs` | Address-to-segment and internal-offset resolution |
| `lib/segment/src/vector_storage/chunked_mmap_vectors.rs` | Chunk lookup by base address |
| `lib/segment/src/segment/segment_ops.rs` | Vector/ID swap coordination and graph rebuild entry point |
| `lib/segment/src/id_tracker/immutable_id_tracker.rs` | ID mappings, deletion bits, and version swaps for the immutable tracker |
| `lib/segment/src/vector_storage/dense/appendable_dense_vector_storage.rs` | Appendable dense-vector swap implementation |
| `lib/segment/src/index/hnsw_index/hnsw.rs` | HNSW reconstruction |

## Paper

Kyungbin Kim et al., **“Bauhaus: Restructuring Vector Database for LLM Retrieval on CXL-Based Tiered Memory,”** IEEE Transactions on Computers, vol. 75, no. 4, April 2026.

DOI: [10.1109/TC.2026.3656215](https://doi.org/10.1109/TC.2026.3656215)

## Acknowledgments and License

This repository builds on [Qdrant](https://github.com/qdrant/qdrant), an open-source vector similarity search engine. Standard Qdrant documentation is available in [docs/QUICK_START.md](docs/QUICK_START.md) and the bundled `docs/` directory.

Qdrant is licensed under Apache License 2.0. See [LICENSE](LICENSE) and the source-file notices. The Bauhaus kernel and HMSDK components have their own applicable licenses.
