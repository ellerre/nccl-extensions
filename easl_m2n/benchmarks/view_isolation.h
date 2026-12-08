#ifndef EASL_BENCH_VIEW_ISOLATION_H_
#define EASL_BENCH_VIEW_ISOLATION_H_

// View benchmark replicas have shape [1, shards]. Only axis 1 can isolate
// domains; replicated tensors must be sent to every domain separately.
inline int chooseViewIsolationAxes(int shards, double totalBytes,
                                   double replicatedBytes, double maxExtra) {
  if (shards <= 1 || totalBytes <= 0) return 0;
  const double extra = replicatedBytes * (shards - 1);
  return extra <= totalBytes * maxExtra ? 2 : 0;
}

#endif
