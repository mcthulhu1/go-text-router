package ratelimit

import (
	"sync"
	"testing"
	"time"
)

func TestLimiter_Allow(t *testing.T) {
	lim := NewLimiter(10, 5) // 10/sec, burst 5

	// Should allow burst.
	for i := range 5 {
		if !lim.Allow() {
			t.Errorf("request %d should be allowed within burst", i+1)
		}
	}

	// Burst exhausted, should deny.
	if lim.Allow() {
		t.Error("request should be denied after burst exhausted")
	}
}

func TestLimiter_Refill(t *testing.T) {
	lim := NewLimiter(100, 5)

	// Exhaust burst.
	for range 5 {
		lim.Allow()
	}

	// Wait for refill.
	time.Sleep(60 * time.Millisecond) // ~6 tokens at 100/sec

	if !lim.Allow() {
		t.Error("request should be allowed after refill")
	}
}

func TestLimiter_AllowN(t *testing.T) {
	lim := NewLimiter(10, 10)

	if !lim.AllowN(5) {
		t.Error("AllowN(5) should succeed with 10 tokens")
	}
	if !lim.AllowN(5) {
		t.Error("AllowN(5) should succeed with 5 remaining tokens")
	}
	if lim.AllowN(1) {
		t.Error("AllowN(1) should fail with 0 tokens")
	}
}

func TestLimiter_Concurrent(t *testing.T) {
	lim := NewLimiter(1000, 100)

	var wg sync.WaitGroup
	allowed := make(chan struct{}, 200)

	for range 200 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if lim.Allow() {
				allowed <- struct{}{}
			}
		}()
	}

	wg.Wait()
	close(allowed)

	count := len(allowed)
	// Burst is 100, so at most ~100 should be allowed immediately.
	if count > 110 { // small margin for timing
		t.Errorf("expected ~100 allowed, got %d", count)
	}
}

func TestPerClassLimiter(t *testing.T) {
	pcl := NewPerClassLimiter(10, 3)

	// Class A: should allow 3 (burst).
	for i := range 3 {
		if !pcl.Allow("A") {
			t.Errorf("class A request %d should be allowed", i+1)
		}
	}
	if pcl.Allow("A") {
		t.Error("class A should be denied after burst")
	}

	// Class B: independent limiter, should still allow.
	if !pcl.Allow("B") {
		t.Error("class B should be allowed (separate limiter)")
	}
}

func BenchmarkLimiter_Allow(b *testing.B) {
	lim := NewLimiter(1e9, 1e9) // effectively unlimited for benchmark

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		lim.Allow()
	}
}
