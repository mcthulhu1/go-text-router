package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"time"

	"github.com/mcthulhu1/go-text-router/internal/classifier"
	"github.com/mcthulhu1/go-text-router/internal/metrics"
	"github.com/mcthulhu1/go-text-router/internal/ratelimit"
	"github.com/mcthulhu1/go-text-router/internal/router"
)

type classifyRequest struct {
	Text string `json:"text"`
}

type classifyResponse struct {
	Class      string  `json:"class"`
	Confidence float64 `json:"confidence"`
	LatencyUS  int64   `json:"latency_us"`
	RoutedTo   string  `json:"routed_to,omitempty"`
	Action     string  `json:"action"`
}

func main() {
	modelPath := flag.String("model", "model.bin", "path to trained model file")
	port := flag.Int("port", 8080, "server port")
	rateLimit := flag.Float64("rate", 1000, "requests per second per class")
	burst := flag.Int("burst", 100, "rate limiter burst size")
	minConfidence := flag.Float64("min-confidence", 0.3, "minimum confidence for routing")
	flag.Parse()

	clf := classifier.New()
	log.Printf("loading model from %s", *modelPath)
	if err := clf.LoadModel(*modelPath); err != nil {
		log.Fatalf("failed to load model: %v", err)
	}
	log.Printf("model loaded, classes: %v", clf.Classes())

	// TODO: load from config file instead of hardcoding
	rtr, err := router.New(router.Config{
		Routes: []router.Route{
			{Class: "World", Action: router.ActionForward, Target: "world-news-queue"},
			{Class: "Sports", Action: router.ActionForward, Target: "sports-queue"},
			{Class: "Business", Action: router.ActionForward, Target: "business-alerts"},
			{Class: "Sci/Tech", Action: router.ActionForward, Target: "tech-digest"},
		},
		DefaultAction: router.ActionLog,
		MinConfidence: *minConfidence,
	})
	if err != nil {
		log.Fatalf("failed to create router: %v", err)
	}

	limiter := ratelimit.NewPerClassLimiter(*rateLimit, *burst)
	met := metrics.New()

	http.HandleFunc("/classify", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}

		var req classifyRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "invalid request body", http.StatusBadRequest)
			return
		}
		if req.Text == "" {
			http.Error(w, `{"error": "text field is required"}`, http.StatusBadRequest)
			return
		}

		start := time.Now()
		pred := clf.Classify(req.Text)
		latency := time.Since(start)

		met.RecordClassification(pred.Class, latency)

		if !limiter.Allow(pred.Class) {
			met.RecordRateLimited()
			http.Error(w, `{"error": "rate limited"}`, http.StatusTooManyRequests)
			return
		}

		result := rtr.Route(pred.Class, pred.Confidence)
		met.RecordRoute(result.Target)

		resp := classifyResponse{
			Class:      pred.Class,
			Confidence: pred.Confidence,
			LatencyUS:  latency.Microseconds(),
			RoutedTo:   result.Target,
			Action:     string(result.Action),
		}

		w.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(w).Encode(resp); err != nil {
			log.Printf("json encode: %v", err)
		}
	})

	http.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"status": "ok"}`))
	})

	http.Handle("/metrics", met.Handler())

	addr := fmt.Sprintf(":%d", *port)
	log.Printf("starting server on %s", addr)
	if err := http.ListenAndServe(addr, nil); err != nil {
		log.Fatalf("server failed: %v", err)
	}
}
