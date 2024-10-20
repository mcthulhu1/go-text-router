package classifier_test

import (
	"testing"

	"github.com/mcthulhu1/go-text-router/internal/classifier"
	"github.com/mcthulhu1/go-text-router/internal/router"
)

// TestFullPipeline exercises the complete path:
// raw text -> tokenize -> tfidf -> classify -> route decision.
func TestFullPipeline(t *testing.T) {
	// Train a small model.
	texts := []string{
		"stock market rises on strong quarterly earnings report",
		"shares rally after positive revenue forecast",
		"investors optimistic about economic growth",
		"dow jones hits record high on trade deal",
		"football team wins championship in overtime",
		"basketball player scores career-high 50 points",
		"tennis star advances to grand slam final",
		"olympic athletes break world records",
		"researchers publish findings on dark matter detection",
		"researchers publish breakthrough in quantum computing",
		"NASA launches satellite to study climate change",
		"tech company announces new chip architecture",
	}
	labels := []string{
		"Business", "Business", "Business", "Business",
		"Sports", "Sports", "Sports", "Sports",
		"Sci/Tech", "Sci/Tech", "Sci/Tech", "Sci/Tech",
	}

	clf := classifier.New()
	if err := clf.Train(texts, labels, 1.0); err != nil {
		t.Fatalf("train: %v", err)
	}

	rtr, err := router.New(router.Config{
		Routes: []router.Route{
			{Class: "Business", Action: router.ActionForward, Target: "biz-queue"},
			{Class: "Sports", Action: router.ActionForward, Target: "sports-queue"},
			{Class: "Sci/Tech", Action: router.ActionForward, Target: "tech-queue"},
		},
		DefaultAction: router.ActionLog,
		MinConfidence: 0.3,
	})
	if err != nil {
		t.Fatalf("router: %v", err)
	}

	tests := []struct {
		text          string
		wantClass     string
		wantTarget    string
		wantRouted    bool
	}{
		{
			text:       "markets surge on earnings beat",
			wantClass:  "Business",
			wantTarget: "biz-queue",
			wantRouted: true,
		},
		{
			text:       "goalkeeper saves penalty in final minute",
			wantClass:  "Sports",
			wantTarget: "sports-queue",
			wantRouted: true,
		},
		{
			text:       "researchers develop faster neural network training",
			wantClass:  "Sci/Tech",
			wantTarget: "tech-queue",
			wantRouted: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.text[:30], func(t *testing.T) {
			pred := clf.Classify(tc.text)
			if pred.Class != tc.wantClass {
				t.Errorf("classify(%q) = %s, want %s (confidence: %.3f, scores: %v)",
					tc.text, pred.Class, tc.wantClass, pred.Confidence, pred.Scores)
			}

			result := rtr.Route(pred.Class, pred.Confidence)
			if result.Target != tc.wantTarget {
				t.Errorf("route target = %s, want %s", result.Target, tc.wantTarget)
			}
			if result.Routed != tc.wantRouted {
				t.Errorf("routed = %v, want %v", result.Routed, tc.wantRouted)
			}
		})
	}
}

// TestSaveLoadPipeline verifies the full model survives serialization.
func TestSaveLoadPipeline(t *testing.T) {
	texts := []string{
		"market rally earnings growth",
		"shares revenue profit quarterly",
		"goal scored match championship",
		"player team wins tournament",
	}
	labels := []string{"Business", "Business", "Sports", "Sports"}

	clf := classifier.New()
	if err := clf.Train(texts, labels, 1.0); err != nil {
		t.Fatalf("train: %v", err)
	}

	tmpPath := t.TempDir() + "/model.bin"
	if err := clf.SaveModel(tmpPath); err != nil {
		t.Fatalf("save: %v", err)
	}

	clf2 := classifier.New()
	if err := clf2.LoadModel(tmpPath); err != nil {
		t.Fatalf("load: %v", err)
	}

	// Both models should agree.
	input := "stock market gains on positive earnings"
	p1 := clf.Classify(input)
	p2 := clf2.Classify(input)
	if p1.Class != p2.Class {
		t.Errorf("prediction mismatch after save/load: %s vs %s", p1.Class, p2.Class)
	}
}
