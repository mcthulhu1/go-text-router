package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"time"

	"github.com/mcthulhu1/go-text-router/internal/classifier"
)

type classifyRequest struct {
	Text string `json:"text"`
}

type classifyResponse struct {
	Class      string  `json:"class"`
	Confidence float64 `json:"confidence"`
	LatencyUS  int64   `json:"latency_us"`
}

func main() {
	modelPath := flag.String("model", "model.bin", "path to trained model file")
	port := flag.Int("port", 8080, "server port")
	flag.Parse()

	clf := classifier.New()
	log.Printf("loading model from %s", *modelPath)
	if err := clf.LoadModel(*modelPath); err != nil {
		log.Fatalf("failed to load model: %v", err)
	}
	log.Printf("model loaded, classes: %v", clf.Classes())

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

		resp := classifyResponse{
			Class:      pred.Class,
			Confidence: pred.Confidence,
			LatencyUS:  latency.Microseconds(),
		}

		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(resp)
	})

	http.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"status": "ok"}`))
	})

	addr := fmt.Sprintf(":%d", *port)
	log.Printf("starting server on %s", addr)
	if err := http.ListenAndServe(addr, nil); err != nil {
		log.Fatalf("server failed: %v", err)
	}
}
