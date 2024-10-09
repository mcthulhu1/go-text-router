package router

import (
	"testing"
)

func newTestRouter(t *testing.T) *Router {
	t.Helper()
	r, err := New(Config{
		Routes: []Route{
			{Class: "Business", Action: ActionForward, Target: "business-queue"},
			{Class: "Sports", Action: ActionForward, Target: "sports-queue"},
			{Class: "Sci/Tech", Action: ActionForward, Target: "tech-digest"},
		},
		DefaultAction: ActionLog,
		MinConfidence: 0.3,
	})
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	return r
}

func TestRoute_KnownClass(t *testing.T) {
	r := newTestRouter(t)

	result := r.Route("Business", 0.85)
	if result.Action != ActionForward {
		t.Errorf("expected forward, got %s", result.Action)
	}
	if result.Target != "business-queue" {
		t.Errorf("expected business-queue, got %s", result.Target)
	}
	if !result.Routed {
		t.Error("expected routed=true")
	}
}

func TestRoute_UnknownClass(t *testing.T) {
	r := newTestRouter(t)

	result := r.Route("Politics", 0.9)
	if result.Action != ActionLog {
		t.Errorf("expected default action log, got %s", result.Action)
	}
	if result.Routed {
		t.Error("expected routed=false for unknown class")
	}
}

func TestRoute_LowConfidence(t *testing.T) {
	r := newTestRouter(t)

	result := r.Route("Business", 0.1)
	if result.Action != ActionLog {
		t.Errorf("expected default action for low confidence, got %s", result.Action)
	}
	if result.Routed {
		t.Error("expected routed=false for low confidence")
	}
}

func TestRoute_BoundaryConfidence(t *testing.T) {
	r := newTestRouter(t)

	// Exactly at threshold.
	result := r.Route("Business", 0.3)
	if result.Action != ActionForward {
		t.Errorf("expected forward at exact threshold, got %s", result.Action)
	}

	// Just below.
	result = r.Route("Business", 0.29)
	if result.Action != ActionLog {
		t.Errorf("expected default below threshold, got %s", result.Action)
	}
}

func TestNew_Validation(t *testing.T) {
	// Missing class.
	_, err := New(Config{
		Routes: []Route{{Action: ActionForward}},
	})
	if err == nil {
		t.Error("expected error for route without class")
	}

	// Missing action.
	_, err = New(Config{
		Routes: []Route{{Class: "A"}},
	})
	if err == nil {
		t.Error("expected error for route without action")
	}
}
