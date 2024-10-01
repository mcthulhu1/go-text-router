// Package tokenizer provides Unicode-aware text preprocessing for classification.
package tokenizer

import (
	"strings"
	"unicode"
)

// Tokenizer splits and normalizes text for downstream classification.
type Tokenizer struct {
	stopWords  map[string]struct{}
	minLen     int
	maxNGram   int
	lowercase  bool
}

type Option func(*Tokenizer)

func WithStopWords(words []string) Option {
	return func(t *Tokenizer) {
		t.stopWords = make(map[string]struct{}, len(words))
		for _, w := range words {
			t.stopWords[strings.ToLower(w)] = struct{}{}
		}
	}
}

func WithMinLength(n int) Option {
	return func(t *Tokenizer) {
		t.minLen = n
	}
}

func WithNGrams(n int) Option {
	return func(t *Tokenizer) {
		t.maxNGram = n
	}
}

// New creates a Tokenizer with the given options.
// Defaults: English stop words, min length 2, unigrams + bigrams.
func New(opts ...Option) *Tokenizer {
	t := &Tokenizer{
		stopWords: defaultStopWords(),
		minLen:    2,
		maxNGram:  2,
		lowercase: true,
	}
	for _, o := range opts {
		o(t)
	}
	return t
}

// Tokenize splits text into normalized tokens.
func (t *Tokenizer) Tokenize(text string) []string {
	if text == "" {
		return nil
	}

	normalized := t.normalize(text)
	words := t.split(normalized)

	var filtered []string
	for _, w := range words {
		if len(w) < t.minLen {
			continue
		}
		if _, stop := t.stopWords[w]; stop {
			continue
		}
		filtered = append(filtered, w)
	}

	if t.maxNGram <= 1 || len(filtered) < 2 {
		return filtered
	}

	return t.addNGrams(filtered)
}

// normalize applies Unicode normalization and lowercasing.
func (t *Tokenizer) normalize(text string) string {
	var b strings.Builder
	b.Grow(len(text))

	// FIXME: only handles latin scripts well, CJK needs word segmentation
	for _, r := range text {
		switch {
		case unicode.IsLetter(r) || unicode.IsDigit(r):
			if t.lowercase {
				r = unicode.ToLower(r)
			}
			b.WriteRune(r)
		case unicode.IsSpace(r):
			b.WriteRune(' ')
		default:
			// Replace punctuation with space to split on it.
			b.WriteRune(' ')
		}
	}

	return b.String()
}

// split breaks normalized text into words on whitespace.
func (t *Tokenizer) split(text string) []string {
	return strings.Fields(text)
}

// addNGrams appends bigrams (and higher n-grams if configured) to unigrams.
func (t *Tokenizer) addNGrams(unigrams []string) []string {
	result := make([]string, 0, len(unigrams)*2)
	result = append(result, unigrams...)

	for n := 2; n <= t.maxNGram && n <= len(unigrams); n++ {
		for i := 0; i <= len(unigrams)-n; i++ {
			ngram := strings.Join(unigrams[i:i+n], "_")
			result = append(result, ngram)
		}
	}

	return result
}

func defaultStopWords() map[string]struct{} {
	// based on sklearn's english stop words list
	words := []string{
		"a", "about", "all", "also", "an", "and", "any", "are", "as", "at",
		"be", "been", "being", "both", "but", "by", "can", "could", "did",
		"do", "does", "each", "every", "few", "for", "from", "had", "has",
		"have", "he", "her", "here", "him", "his", "how", "if", "in", "into",
		"is", "it", "its", "just", "may", "me", "might", "more", "most", "my",
		"no", "nor", "not", "of", "on", "only", "or", "other", "our", "out",
		"own", "same", "shall", "she", "should", "so", "some", "such", "than",
		"that", "the", "their", "them", "then", "there", "these", "they",
		"this", "those", "to", "up", "us", "very", "was", "we", "were",
		"what", "when", "where", "which", "who", "whom", "will", "with",
		"would", "you", "your",
	}
	m := make(map[string]struct{}, len(words))
	for _, w := range words {
		m[w] = struct{}{}
	}
	return m
}
