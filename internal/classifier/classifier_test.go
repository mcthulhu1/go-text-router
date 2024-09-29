package classifier

import (
	"bytes"
	"testing"
)

func TestTFIDF_Fit(t *testing.T) {
	tfidf := NewTFIDF()
	docs := [][]string{
		{"stock", "market", "rally"},
		{"football", "game", "score"},
		{"stock", "earnings", "report"},
	}

	tfidf.Fit(docs)

	if tfidf.VocabSize() == 0 {
		t.Fatal("vocabulary should not be empty after Fit")
	}

	vocab := tfidf.Vocab()
	if _, ok := vocab["stock"]; !ok {
		t.Error("'stock' should be in vocabulary")
	}
}

func TestTFIDF_Transform(t *testing.T) {
	tfidf := NewTFIDF()
	docs := [][]string{
		{"stock", "market"},
		{"football", "game"},
	}
	tfidf.Fit(docs)

	vec := tfidf.Transform([]string{"stock", "market"})
	if len(vec) == 0 {
		t.Fatal("transform should produce non-empty vector")
	}

	// L2-normalized: sum of squares should be ~1.0.
	var sumSq float64
	for _, v := range vec {
		sumSq += v * v
	}
	if sumSq < 0.99 || sumSq > 1.01 {
		t.Errorf("L2 norm expected ~1.0, got %f", sumSq)
	}
}

func TestTFIDF_Transform_Empty(t *testing.T) {
	tfidf := NewTFIDF()
	tfidf.Fit([][]string{{"hello"}})

	vec := tfidf.Transform(nil)
	if vec != nil {
		t.Errorf("expected nil for empty input, got %v", vec)
	}
}

func TestTFIDF_Transform_UnknownTokens(t *testing.T) {
	tfidf := NewTFIDF()
	tfidf.Fit([][]string{{"hello", "world"}})

	vec := tfidf.Transform([]string{"unknown", "tokens"})
	if len(vec) != 0 {
		t.Errorf("expected empty vector for unknown tokens, got %v", vec)
	}
}

func TestNaiveBayes_FitPredict(t *testing.T) {
	vectors := []map[int]float64{
		{0: 0.8, 1: 0.6},
		{0: 0.7, 1: 0.7},
		{2: 0.9, 3: 0.4},
		{2: 0.8, 3: 0.6},
	}
	labels := []string{"A", "A", "B", "B"}

	nb := NewNaiveBayes()
	if err := nb.Fit(vectors, labels, 4, 1.0); err != nil {
		t.Fatalf("Fit failed: %v", err)
	}

	// Should predict "A" for vector with features 0,1.
	pred := nb.Predict(map[int]float64{0: 0.9, 1: 0.5})
	if pred.Class != "A" {
		t.Errorf("expected class A, got %s", pred.Class)
	}
	if pred.Confidence <= 0 || pred.Confidence > 1 {
		t.Errorf("confidence out of range: %f", pred.Confidence)
	}

	// Should predict "B" for vector with features 2,3.
	pred = nb.Predict(map[int]float64{2: 0.9, 3: 0.5})
	if pred.Class != "B" {
		t.Errorf("expected class B, got %s", pred.Class)
	}
}

func TestNaiveBayes_FitErrors(t *testing.T) {
	nb := NewNaiveBayes()

	// Mismatched lengths.
	err := nb.Fit([]map[int]float64{{0: 1}}, []string{"A", "B"}, 1, 1.0)
	if err == nil {
		t.Error("expected error for mismatched lengths")
	}

	// Empty training set.
	err = nb.Fit(nil, nil, 1, 1.0)
	if err == nil {
		t.Error("expected error for empty training set")
	}

	// Bad alpha.
	err = nb.Fit([]map[int]float64{{0: 1}}, []string{"A"}, 1, 0)
	if err == nil {
		t.Error("expected error for zero alpha")
	}
}

func TestNaiveBayes_SaveLoad(t *testing.T) {
	vectors := []map[int]float64{
		{0: 0.8, 1: 0.6},
		{2: 0.9, 3: 0.4},
	}
	labels := []string{"A", "B"}

	nb := NewNaiveBayes()
	if err := nb.Fit(vectors, labels, 4, 1.0); err != nil {
		t.Fatalf("Fit failed: %v", err)
	}

	// Save.
	var buf bytes.Buffer
	if err := nb.Save(&buf); err != nil {
		t.Fatalf("Save failed: %v", err)
	}

	// Load into new instance.
	nb2 := NewNaiveBayes()
	if err := nb2.Load(&buf); err != nil {
		t.Fatalf("Load failed: %v", err)
	}

	// Predictions should match.
	vec := map[int]float64{0: 0.9}
	p1 := nb.Predict(vec)
	p2 := nb2.Predict(vec)
	if p1.Class != p2.Class {
		t.Errorf("predictions differ after save/load: %s vs %s", p1.Class, p2.Class)
	}
}

func TestClassifier_TrainAndClassify(t *testing.T) {
	texts := []string{
		"stock market rises on strong earnings",
		"shares rally after quarterly report",
		"investors optimistic about growth",
		"football team wins championship game",
		"basketball player scores record points",
		"tennis match ends in dramatic tiebreak",
	}
	labels := []string{
		"Business", "Business", "Business",
		"Sports", "Sports", "Sports",
	}

	c := New()
	if err := c.Train(texts, labels, 1.0); err != nil {
		t.Fatalf("Train failed: %v", err)
	}

	pred := c.Classify("market gains on positive earnings data")
	if pred.Class != "Business" {
		t.Errorf("expected Business, got %s", pred.Class)
	}

	pred = c.Classify("player scored three goals in the match")
	if pred.Class != "Sports" {
		t.Errorf("expected Sports, got %s", pred.Class)
	}
}

func TestClassifier_SaveLoadModel(t *testing.T) {
	texts := []string{
		"stock market up", "shares rally",
		"goal scored match", "player wins game",
	}
	labels := []string{"Business", "Business", "Sports", "Sports"}

	c := New()
	if err := c.Train(texts, labels, 1.0); err != nil {
		t.Fatalf("Train failed: %v", err)
	}

	tmpPath := t.TempDir() + "/model.bin"
	if err := c.SaveModel(tmpPath); err != nil {
		t.Fatalf("SaveModel failed: %v", err)
	}

	c2 := New()
	if err := c2.LoadModel(tmpPath); err != nil {
		t.Fatalf("LoadModel failed: %v", err)
	}

	// Should produce same predictions.
	p1 := c.Classify("market gains")
	p2 := c2.Classify("market gains")
	if p1.Class != p2.Class {
		t.Errorf("predictions differ after save/load: %s vs %s", p1.Class, p2.Class)
	}
}

func BenchmarkClassify(b *testing.B) {
	texts := make([]string, 200)
	labels := make([]string, 200)
	for i := range 100 {
		texts[i] = "stock market earnings rally growth quarterly"
		labels[i] = "Business"
		texts[100+i] = "football basketball game score player team"
		labels[100+i] = "Sports"
	}

	c := New()
	if err := c.Train(texts, labels, 1.0); err != nil {
		b.Fatalf("Train failed: %v", err)
	}

	input := "Global stock markets showed strong gains today"

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		c.Classify(input)
	}
}
