"""Measure wall-clock prediction latency and serialized estimator size."""
import time, pickle
import numpy as np


def benchmark_predict(model,X,repeats=10):
    if len(X)==0 or repeats<1: raise ValueError("Nonempty batch and positive repetitions required")
    model.predict(X); timings=[]  # warmup
    for _ in range(repeats):
        start=time.perf_counter(); model.predict(X); timings.append(time.perf_counter()-start)
    return {"batch_size":len(X),"median_batch_ms":1000*np.median(timings),"p95_batch_ms":1000*np.quantile(timings,.95),"serialized_bytes":len(pickle.dumps(model))}


def torch_parameters(model):
    return {"total":sum(p.numel() for p in model.parameters()),"trainable":sum(p.numel() for p in model.parameters() if p.requires_grad)}
