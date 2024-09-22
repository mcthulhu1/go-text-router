package classifier

import (
	"encoding/gob"
	"fmt"
	"os"

	"github.com/mcthulhu1/go-text-router/pkg/tokenizer"
)

// Classifier wraps tokenizer, TF-IDF, and Naive Bayes into a single
// prediction interface. Thread-safe for concurrent Classify calls
// after training or loading.
type Classifier struct {
	tokenizer *tokenizer.Tokenizer
	tfidf     *TFIDF
	nb        *NaiveBayes
}

func New() *Classifier {
	return &Classifier{
		tokenizer: tokenizer.New(),
		tfidf:     NewTFIDF(),
		nb:        NewNaiveBayes(),
	}
}

// Train builds the TF-IDF vocabulary and trains Naive Bayes on raw text samples.
func (c *Classifier) Train(texts []string, labels []string, alpha float64) error {
	if len(texts) != len(labels) {
		return fmt.Errorf("texts and labels length mismatch: %d vs %d", len(texts), len(labels))
	}

	// Tokenize all documents.
	docs := make([][]string, len(texts))
	for i, text := range texts {
		docs[i] = c.tokenizer.Tokenize(text)
	}

	// Build TF-IDF vocabulary.
	c.tfidf.Fit(docs)

	// Transform to TF-IDF vectors.
	vectors := make([]map[int]float64, len(docs))
	for i, doc := range docs {
		vectors[i] = c.tfidf.Transform(doc)
	}

	// Train Naive Bayes.
	return c.nb.Fit(vectors, labels, c.tfidf.VocabSize(), alpha)
}

// Classify predicts the class of a raw text string.
func (c *Classifier) Classify(text string) Prediction {
	tokens := c.tokenizer.Tokenize(text)
	vec := c.tfidf.Transform(tokens)
	return c.nb.Predict(vec)
}

func (c *Classifier) Classes() []string {
	return c.nb.Classes()
}

// --- Full model serialization (TF-IDF + NB together) ---

// savedModel combines TF-IDF and NB state into a single gob-encodable struct
// so we only need one encoder/decoder pair per stream.
type savedModel struct {
	Vocab    map[string]int
	IDF      []float64
	DocCount int
	NB       nbModel
}

func (c *Classifier) SaveModel(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("create model file: %w", err)
	}
	defer f.Close()

	m := savedModel{
		Vocab:    c.tfidf.Vocab(),
		IDF:      c.tfidf.idf,
		DocCount: c.tfidf.docCount,
		NB: nbModel{
			Classes:              c.nb.classes,
			LogPrior:             c.nb.logPrior,
			LogLikelihood:        c.nb.logLikelihood,
			DefaultLogLikelihood: c.nb.defaultLogLikelihood,
			VocabSize:            c.nb.vocabSize,
		},
	}
	return gob.NewEncoder(f).Encode(m)
}

func (c *Classifier) LoadModel(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("open model file: %w", err)
	}
	defer f.Close()

	var m savedModel
	if err := gob.NewDecoder(f).Decode(&m); err != nil {
		return fmt.Errorf("decode model: %w", err)
	}

	c.tfidf.vocab = m.Vocab
	c.tfidf.idf = m.IDF
	c.tfidf.docCount = m.DocCount

	c.nb.classes = m.NB.Classes
	c.nb.logPrior = m.NB.LogPrior
	c.nb.logLikelihood = m.NB.LogLikelihood
	c.nb.defaultLogLikelihood = m.NB.DefaultLogLikelihood
	c.nb.vocabSize = m.NB.VocabSize
	c.nb.classIndex = make(map[string]int, len(c.nb.classes))
	for i, cls := range c.nb.classes {
		c.nb.classIndex[cls] = i
	}

	return nil
}
