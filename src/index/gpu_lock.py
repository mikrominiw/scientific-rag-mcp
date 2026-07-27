# src/index/gpu_lock.py
"""Process-wide lock serializing GPU forward passes across every model
(BGEM3Embedder, BGEReranker, ...). Per-model-instance locks aren't enough: a
small GPU (6GB) segfaults when two *different* model instances run concurrent
CUDA forward passes from different Python threads at the same instant (e.g.
one thread's embedder.encode() overlapping another thread's
reranker.compute_score()). One process-wide lock serializes all GPU access
regardless of which model owns it."""
import threading

GPU_LOCK = threading.Lock()
