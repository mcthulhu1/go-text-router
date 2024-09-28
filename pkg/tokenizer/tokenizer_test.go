package tokenizer

import (
	"strings"
	"testing"
)

func TestTokenize_Basic(t *testing.T) {
	tok := New()
	tokens := tok.Tokenize("Stock markets rally on positive earnings")

	if len(tokens) == 0 {
		t.Fatal("expected non-empty tokens")
	}

	// "on" is a stop word, should be filtered.
	for _, token := range tokens {
		if token == "on" {
			t.Error("stop word 'on' should be filtered")
		}
	}
}

func TestTokenize_Empty(t *testing.T) {
	tok := New()

	if tokens := tok.Tokenize(""); tokens != nil {
		t.Errorf("expected nil for empty input, got %v", tokens)
	}
}

func TestTokenize_StopWordsOnly(t *testing.T) {
	tok := New()
	tokens := tok.Tokenize("the a an is are")

	// All stop words + short tokens -> nothing left for unigrams.
	// Bigrams also empty since no unigrams survive.
	if len(tokens) != 0 {
		t.Errorf("expected empty tokens for stop-words-only input, got %v", tokens)
	}
}

func TestTokenize_Unicode(t *testing.T) {
	tok := New()
	tokens := tok.Tokenize("Ölpreis steigt in München um 15%")

	found := false
	for _, token := range tokens {
		if token == "ölpreis" {
			found = true
			break
		}
	}
	if !found {
		t.Errorf("expected Unicode token 'ölpreis', got tokens: %v", tokens)
	}
}

func TestTokenize_LongText(t *testing.T) {
	tok := New()

	// 10K words -- should not panic or be unreasonably slow.
	long := strings.Repeat("stock market rally earnings report growth ", 1700)
	tokens := tok.Tokenize(long)

	if len(tokens) == 0 {
		t.Error("expected non-empty tokens for long input")
	}
}

func TestTokenize_Punctuation(t *testing.T) {
	tok := New()
	tokens := tok.Tokenize("hello, world! this is a test... right?")

	for _, token := range tokens {
		for _, r := range token {
			if r == ',' || r == '!' || r == '.' || r == '?' {
				t.Errorf("punctuation found in token: %s", token)
			}
		}
	}
}

func TestTokenize_NGrams(t *testing.T) {
	tok := New(WithNGrams(2))
	tokens := tok.Tokenize("stock market rally")

	hasBigram := false
	for _, token := range tokens {
		if token == "stock_market" || token == "market_rally" {
			hasBigram = true
			break
		}
	}
	if !hasBigram {
		t.Errorf("expected bigrams in output, got: %v", tokens)
	}
}

func TestTokenize_UnigramsOnly(t *testing.T) {
	tok := New(WithNGrams(1))
	tokens := tok.Tokenize("stock market rally")

	for _, token := range tokens {
		if strings.Contains(token, "_") {
			t.Errorf("unexpected n-gram with unigrams-only: %s", token)
		}
	}
}

func TestTokenize_MinLength(t *testing.T) {
	tok := New(WithMinLength(4))
	tokens := tok.Tokenize("I am a big fan of Go")

	for _, token := range tokens {
		if len(token) < 4 && !strings.Contains(token, "_") {
			t.Errorf("token shorter than min length 4: %s", token)
		}
	}
}

func TestTokenize_CustomStopWords(t *testing.T) {
	tok := New(WithStopWords([]string{"stock", "market"}))
	tokens := tok.Tokenize("stock market rally earnings")

	for _, token := range tokens {
		if token == "stock" || token == "market" {
			t.Errorf("custom stop word found: %s", token)
		}
	}
}

func BenchmarkTokenize(b *testing.B) {
	tok := New()
	text := "Global stock markets showed strong gains today as technology companies reported better than expected quarterly earnings driving investor optimism"

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tok.Tokenize(text)
	}
}
