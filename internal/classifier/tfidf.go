package classifier

import (
	"math"
	"sort"
)

// TFIDF computes Term Frequency-Inverse Document Frequency vectors.
// Vocabulary is built during Fit and fixed for Transform.
type TFIDF struct {
	// vocab maps token -> index in the vector.
	vocab map[string]int
	// idf stores inverse document frequency per token index.
	idf []float64
	// docCount is the number of documents seen during Fit.
	docCount int
}

func NewTFIDF() *TFIDF {
	return &TFIDF{
		vocab: make(map[string]int),
	}
}

// Fit builds vocabulary and computes IDF from a corpus of tokenized documents.
func (t *TFIDF) Fit(docs [][]string) {
	df := make(map[string]int) // document frequency per token
	t.docCount = len(docs)

	for _, doc := range docs {
		seen := make(map[string]struct{})
		for _, token := range doc {
			if _, ok := seen[token]; ok {
				continue
			}
			seen[token] = struct{}{}
			df[token]++
		}
	}

	// Build vocabulary sorted alphabetically for deterministic indices.
	tokens := make([]string, 0, len(df))
	for token := range df {
		tokens = append(tokens, token)
	}
	sort.Strings(tokens)

	t.vocab = make(map[string]int, len(tokens))
	t.idf = make([]float64, len(tokens))

	for i, token := range tokens {
		t.vocab[token] = i
		// smooth IDF: log((1+N)/(1+df)) + 1
		t.idf[i] = math.Log(float64(1+t.docCount)/float64(1+df[token])) + 1.0
	}
}

// Transform converts a tokenized document into a TF-IDF sparse vector.
// Returns a map of vocab index -> TF-IDF weight (only non-zero entries).
func (t *TFIDF) Transform(tokens []string) map[int]float64 {
	if len(tokens) == 0 {
		return nil
	}

	// Term frequency.
	tf := make(map[int]int)
	for _, token := range tokens {
		if idx, ok := t.vocab[token]; ok {
			tf[idx]++
		}
	}

	// TF-IDF = tf * idf, then L2-normalize.
	vec := make(map[int]float64, len(tf))
	var norm float64

	for idx, count := range tf {
		weight := float64(count) * t.idf[idx]
		vec[idx] = weight
		norm += weight * weight
	}

	if norm == 0 {
		return vec
	}

	norm = math.Sqrt(norm)
	for idx := range vec {
		vec[idx] /= norm
	}

	return vec
}

func (t *TFIDF) VocabSize() int {
	return len(t.vocab)
}

func (t *TFIDF) Vocab() map[string]int {
	cp := make(map[string]int, len(t.vocab))
	for k, v := range t.vocab {
		cp[k] = v
	}
	return cp
}
