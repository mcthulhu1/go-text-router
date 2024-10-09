// Package ratelimit implements a token bucket rate limiter.
package ratelimit

import (
	"sync"
	"time"
)

// Limiter implements a token bucket rate limiter.
// Safe for concurrent use.
type Limiter struct {
	mu       sync.Mutex
	rate     float64   // tokens per second
	burst    int       // max tokens (bucket capacity)
	tokens   float64   // current tokens
	lastTime time.Time // last refill time
}

func NewLimiter(rate float64, burst int) *Limiter {
	return &Limiter{
		rate:     rate,
		burst:    burst,
		tokens:   float64(burst),
		lastTime: time.Now(),
	}
}

func (l *Limiter) Allow() bool {
	return l.AllowN(1)
}

func (l *Limiter) AllowN(n int) bool {
	l.mu.Lock()
	defer l.mu.Unlock()

	l.refill()

	cost := float64(n)
	if l.tokens < cost {
		return false
	}
	l.tokens -= cost
	return true
}

// refill adds tokens based on elapsed time. Must be called under lock.
func (l *Limiter) refill() {
	now := time.Now()
	elapsed := now.Sub(l.lastTime).Seconds()
	l.lastTime = now

	l.tokens += elapsed * l.rate
	if l.tokens > float64(l.burst) {
		l.tokens = float64(l.burst)
	}
}

// PerClassLimiter manages separate rate limiters per class.
type PerClassLimiter struct {
	mu       sync.RWMutex
	limiters map[string]*Limiter
	rate     float64
	burst    int
}

func NewPerClassLimiter(rate float64, burst int) *PerClassLimiter {
	return &PerClassLimiter{
		limiters: make(map[string]*Limiter),
		rate:     rate,
		burst:    burst,
	}
}

func (p *PerClassLimiter) Allow(class string) bool {
	p.mu.RLock()
	lim, ok := p.limiters[class]
	p.mu.RUnlock()

	if ok {
		return lim.Allow()
	}

	// Create limiter for new class.
	p.mu.Lock()
	// Double-check under write lock.
	if lim, ok = p.limiters[class]; ok {
		p.mu.Unlock()
		return lim.Allow()
	}
	lim = NewLimiter(p.rate, p.burst)
	p.limiters[class] = lim
	p.mu.Unlock()

	return lim.Allow()
}
