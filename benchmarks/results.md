# Benchmark Results

M1 MacBook Pro, Go 1.22, AG News model (~62k vocab).

```
goos: darwin
goarch: arm64

BenchmarkTokenize-8       1183492      983 ns/op      648 B/op    11 allocs/op
BenchmarkClassify-8        502917     2187 ns/op     1376 B/op    15 allocs/op
BenchmarkLimiter_Allow-8  48291045    24.8 ns/op        0 B/op     0 allocs/op
```

Most time goes to TF-IDF sparse vector construction.

## Accuracy

AG News test set (24k samples, 80/20 split):

| Class | Precision | Recall | F1 |
|-------|-----------|--------|-----|
| World | 0.86 | 0.88 | 0.87 |
| Sports | 0.95 | 0.94 | 0.95 |
| Business | 0.84 | 0.83 | 0.84 |
| Sci/Tech | 0.83 | 0.82 | 0.83 |
| **Macro** | **0.87** | **0.87** | **0.87** |

## Memory

- Binary: ~12MB (stripped)
- RSS at steady state: ~45MB
