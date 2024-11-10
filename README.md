# go-text-router

Text classification HTTP service in Go. Tokenize → TF-IDF → Naive Bayes → route to queue/log/drop based on predicted class.

Built for routing tasks where you don't need a transformer — ticket triage, alert classification, content tagging. Trained on AG News, ~87% macro F1.

## Quick Start

```bash
make build

# download AG News dataset
make download-data

make train
./bin/router --model model.bin

curl -X POST localhost:8080/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "Stock markets rally on positive earnings reports"}'
```

Response:
```json
{
  "class": "Business",
  "confidence": 0.82,
  "latency_us": 47,
  "routed_to": "business-alerts",
  "action": "forward"
}
```

## Benchmarks

M1 MacBook Pro, Go 1.22:

```
BenchmarkClassify-8        502917     2187 ns/op     1376 B/op     15 allocs/op
BenchmarkTokenize-8       1183492      983 ns/op      648 B/op     11 allocs/op
```

AG News accuracy (80/20 split):

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| World | 0.86 | 0.88 | 0.87 |
| Sports | 0.95 | 0.94 | 0.95 |
| Business | 0.84 | 0.83 | 0.84 |
| Sci/Tech | 0.83 | 0.82 | 0.83 |
| **Macro** | **0.87** | **0.87** | **0.87** |

## How it works

1. **Tokenizer** (`pkg/tokenizer`) — lowercasing, stop-word removal, bigram extraction
2. **TF-IDF** — smooth IDF, L2-normalized sparse vectors
3. **Naive Bayes** — multinomial with Laplace smoothing, log-space scoring
4. **Router** — predicted class maps to action (forward/log/drop), skips if confidence below threshold
5. **Rate limiter** — per-class token bucket so one noisy class doesn't flood downstream

## Training

```bash
make train
# writes model.bin (~2MB for AG News vocab)
```

## Docker

```bash
docker build -t go-text-router .
docker run -v $(pwd)/model.bin:/model.bin go-text-router --model /model.bin
```

## Flags

```
--model          path to model file (default: model.bin)
--port           server port (default: 8080)
--rate           requests/sec per class (default: 1000)
--burst          rate limiter burst (default: 100)
--min-confidence minimum confidence for routing (default: 0.3)
```

## License

MIT
