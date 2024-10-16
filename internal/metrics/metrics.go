// Package metrics tracks classification and routing statistics.
package metrics

import (
	"fmt"
	"net/http"
	"sync"
	"sync/atomic"
	"time"
)

// Metrics tracks request counts and latencies.
// Safe for concurrent use.
type Metrics struct {
	mu              sync.Mutex
	classifyCount   map[string]*atomic.Int64
	routeCount      map[string]*atomic.Int64
	rateLimited     atomic.Int64
	totalClassified atomic.Int64
	totalLatencyUS  atomic.Int64
}

func New() *Metrics {
	return &Metrics{
		classifyCount: make(map[string]*atomic.Int64),
		routeCount:    make(map[string]*atomic.Int64),
	}
}

func (m *Metrics) getOrCreate(store map[string]*atomic.Int64, key string) *atomic.Int64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	c, ok := store[key]
	if !ok {
		c = &atomic.Int64{}
		store[key] = c
	}
	return c
}

func (m *Metrics) RecordClassification(class string, latency time.Duration) {
	m.getOrCreate(m.classifyCount, class).Add(1)
	m.totalClassified.Add(1)
	m.totalLatencyUS.Add(latency.Microseconds())
}

func (m *Metrics) RecordRoute(target string) {
	m.getOrCreate(m.routeCount, target).Add(1)
}

func (m *Metrics) RecordRateLimited() {
	m.rateLimited.Add(1)
}

func (m *Metrics) Handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")

		total := m.totalClassified.Load()
		fmt.Fprintf(w, "classify_total %d\n", total)

		if total > 0 {
			avgUS := m.totalLatencyUS.Load() / total
			fmt.Fprintf(w, "classify_latency_avg_us %d\n", avgUS)
		}

		m.mu.Lock()
		for class, c := range m.classifyCount {
			fmt.Fprintf(w, "classify_by_class{class=%q} %d\n", class, c.Load())
		}
		for target, c := range m.routeCount {
			fmt.Fprintf(w, "route_by_target{target=%q} %d\n", target, c.Load())
		}
		m.mu.Unlock()

		fmt.Fprintf(w, "rate_limited_total %d\n", m.rateLimited.Load())
	})
}
