package main

import (
	"encoding/csv"
	"encoding/gob"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"math/rand"
	"os"
	"sort"
	"strings"
	"time"
	"unicode"
)

// based on sklearn's english stop words list
var defaultStopWords = map[string]struct{}{
	"a": {}, "about": {}, "all": {}, "also": {}, "an": {}, "and": {}, "any": {},
	"are": {}, "as": {}, "at": {}, "be": {}, "been": {}, "being": {}, "both": {},
	"but": {}, "by": {}, "can": {}, "could": {}, "did": {}, "do": {}, "does": {},
	"each": {}, "every": {}, "few": {}, "for": {}, "from": {}, "had": {}, "has": {},
	"have": {}, "he": {}, "her": {}, "here": {}, "him": {}, "his": {}, "how": {},
	"if": {}, "in": {}, "into": {}, "is": {}, "it": {}, "its": {}, "just": {},
	"may": {}, "me": {}, "might": {}, "more": {}, "most": {}, "my": {}, "no": {},
	"nor": {}, "not": {}, "of": {}, "on": {}, "only": {}, "or": {}, "other": {},
	"our": {}, "out": {}, "own": {}, "same": {}, "shall": {}, "she": {},
	"should": {}, "so": {}, "some": {}, "such": {}, "than": {}, "that": {},
	"the": {}, "their": {}, "them": {}, "then": {}, "there": {}, "these": {},
	"they": {}, "this": {}, "those": {}, "to": {}, "up": {}, "us": {}, "very": {},
	"was": {}, "we": {}, "were": {}, "what": {}, "when": {}, "where": {},
	"which": {}, "who": {}, "whom": {}, "will": {}, "with": {}, "would": {},
	"you": {}, "your": {},
}

func tokenize(text string) []string {
	if text == "" {
		return nil
	}

	var b strings.Builder
	b.Grow(len(text))
	for _, r := range text {
		switch {
		case unicode.IsLetter(r) || unicode.IsDigit(r):
			b.WriteRune(unicode.ToLower(r))
		case unicode.IsSpace(r):
			b.WriteRune(' ')
		default:
			b.WriteRune(' ')
		}
	}

	words := strings.Fields(b.String())
	var filtered []string
	for _, w := range words {
		if len(w) < 2 {
			continue
		}
		if _, ok := defaultStopWords[w]; ok {
			continue
		}
		filtered = append(filtered, w)
	}

	// unigrams + bigrams
	result := make([]string, 0, len(filtered)*2)
	result = append(result, filtered...)
	for i := 0; i < len(filtered)-1; i++ {
		result = append(result, filtered[i]+"_"+filtered[i+1])
	}
	return result
}

// --- tfidf ---

type tfidfVec struct {
	vocab    map[string]int
	idf      []float64
	docCount int
}

func (t *tfidfVec) fit(docs [][]string) {
	df := make(map[string]int)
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

func (t *tfidfVec) transform(tokens []string) map[int]float64 {
	if len(tokens) == 0 {
		return nil
	}

	tf := make(map[int]int)
	for _, token := range tokens {
		if idx, ok := t.vocab[token]; ok {
			tf[idx]++
		}
	}

	vec := make(map[int]float64, len(tf))
	var norm float64
	for idx, count := range tf {
		w := float64(count) * t.idf[idx]
		vec[idx] = w
		norm += w * w
	}

	if norm > 0 {
		norm = math.Sqrt(norm)
		for idx := range vec {
			vec[idx] /= norm
		}
	}
	return vec
}

// --- naive bayes ---

type nbClassifier struct {
	classes    []string
	classIndex map[string]int
	logPrior   []float64
	logLike    []map[int]float64
	defaultLL  []float64
	vocabSize  int
}

func (nb *nbClassifier) fit(vectors []map[int]float64, labels []string, vocabSize int, alpha float64) error {
	if len(vectors) != len(labels) {
		return fmt.Errorf("vectors/labels length mismatch: %d vs %d", len(vectors), len(labels))
	}
	if len(vectors) == 0 {
		return fmt.Errorf("empty training set")
	}

	nb.vocabSize = vocabSize

	classSet := make(map[string]struct{})
	for _, l := range labels {
		classSet[l] = struct{}{}
	}
	nb.classes = make([]string, 0, len(classSet))
	for c := range classSet {
		nb.classes = append(nb.classes, c)
	}
	sort.Strings(nb.classes)

	nb.classIndex = make(map[string]int, len(nb.classes))
	for i, c := range nb.classes {
		nb.classIndex[c] = i
	}

	nC := len(nb.classes)
	nb.logPrior = make([]float64, nC)
	nb.logLike = make([]map[int]float64, nC)
	nb.defaultLL = make([]float64, nC)

	classFeatureSum := make([]map[int]float64, nC)
	classTotalWeight := make([]float64, nC)
	classCount := make([]int, nC)
	for i := range nC {
		classFeatureSum[i] = make(map[int]float64)
	}

	for i, vec := range vectors {
		ci := nb.classIndex[labels[i]]
		classCount[ci]++
		for feat, weight := range vec {
			classFeatureSum[ci][feat] += weight
			classTotalWeight[ci] += weight
		}
	}

	total := float64(len(labels))
	for ci := range nC {
		nb.logPrior[ci] = math.Log(float64(classCount[ci]) / total)
		denom := classTotalWeight[ci] + alpha*float64(vocabSize)
		nb.defaultLL[ci] = math.Log(alpha / denom)
		nb.logLike[ci] = make(map[int]float64, len(classFeatureSum[ci]))
		for feat, w := range classFeatureSum[ci] {
			nb.logLike[ci][feat] = math.Log((w + alpha) / denom)
		}
	}

	return nil
}

func (nb *nbClassifier) predict(vec map[int]float64) (string, float64, map[string]float64) {
	logScores := make([]float64, len(nb.classes))
	for ci := range nb.classes {
		s := nb.logPrior[ci]
		for feat, weight := range vec {
			ll, ok := nb.logLike[ci][feat]
			if !ok {
				ll = nb.defaultLL[ci]
			}
			s += weight * ll
		}
		logScores[ci] = s
	}

	// log-sum-exp for numerical stability
	maxLog := logScores[0]
	bestIdx := 0
	for i, s := range logScores {
		if s > maxLog {
			maxLog = s
			bestIdx = i
		}
	}

	var sumExp float64
	for _, s := range logScores {
		sumExp += math.Exp(s - maxLog)
	}
	logNorm := maxLog + math.Log(sumExp)

	probs := make(map[string]float64, len(nb.classes))
	for i, c := range nb.classes {
		probs[c] = math.Exp(logScores[i] - logNorm)
	}

	return nb.classes[bestIdx], probs[nb.classes[bestIdx]], probs
}

// --- data loading ---

func loadAGNews(path string) ([]string, []string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()

	classNames := map[string]string{
		"1": "World", "2": "Sports", "3": "Business", "4": "Sci/Tech",
	}

	r := csv.NewReader(f)
	var texts, labels []string
	for {
		record, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, nil, err
		}
		if len(record) < 3 {
			continue
		}
		label, ok := classNames[record[0]]
		if !ok {
			continue
		}
		text := record[1]
		if record[2] != "" {
			text += " " + record[2]
		}
		texts = append(texts, text)
		labels = append(labels, label)
	}
	return texts, labels, nil
}


// --- model persistence ---

type savedModel struct {
	Vocab    map[string]int
	IDF      []float64
	DocCount int
	Classes  []string
	LogPrior []float64
	LogLike  []map[int]float64
	DefaultLL []float64
	VocabSize int
}

func saveModel(path string, tf *tfidfVec, nb *nbClassifier) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	m := savedModel{
		Vocab: tf.vocab, IDF: tf.idf, DocCount: tf.docCount,
		Classes: nb.classes, LogPrior: nb.logPrior,
		LogLike: nb.logLike, DefaultLL: nb.defaultLL,
		VocabSize: nb.vocabSize,
	}
	return gob.NewEncoder(f).Encode(m)
}

func loadModel(path string, tf *tfidfVec, nb *nbClassifier) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	var m savedModel
	if err := gob.NewDecoder(f).Decode(&m); err != nil {
		return err
	}
	tf.vocab = m.Vocab
	tf.idf = m.IDF
	tf.docCount = m.DocCount
	nb.classes = m.Classes
	nb.logPrior = m.LogPrior
	nb.logLike = m.LogLike
	nb.defaultLL = m.DefaultLL
	nb.vocabSize = m.VocabSize
	nb.classIndex = make(map[string]int, len(nb.classes))
	for i, c := range nb.classes {
		nb.classIndex[c] = i
	}
	return nil
}

func main() {
	dataPath := flag.String("data", "data/ag_news_train.csv", "path to AG News CSV")
	alpha := flag.Float64("alpha", 1.0, "smoothing parameter")
	testSplit := flag.Float64("test-split", 0.2, "test fraction")
	modelOut := flag.String("out", "model.bin", "output model path")
	seed := flag.Int64("seed", 7, "random seed")
	flag.Parse()

	log.Printf("loading data from %s", *dataPath)
	texts, labels, err := loadAGNews(*dataPath)
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("loaded %d samples", len(texts))

	rng := rand.New(rand.NewSource(*seed))
	perm := rng.Perm(len(texts))
	splitIdx := int(float64(len(texts)) * (1 - *testSplit))

	trainTexts := make([]string, splitIdx)
	trainLabels := make([]string, splitIdx)
	testTexts := make([]string, len(texts)-splitIdx)
	testLabels := make([]string, len(texts)-splitIdx)
	for i, idx := range perm {
		if i < splitIdx {
			trainTexts[i] = texts[idx]
			trainLabels[i] = labels[idx]
		} else {
			testTexts[i-splitIdx] = texts[idx]
			testLabels[i-splitIdx] = labels[idx]
		}
	}

	log.Printf("train: %d, test: %d", len(trainTexts), len(testTexts))

	trainDocs := make([][]string, len(trainTexts))
	for i, t := range trainTexts {
		trainDocs[i] = tokenize(t)
	}

	tf := &tfidfVec{vocab: make(map[string]int)}
	tf.fit(trainDocs)

	trainVectors := make([]map[int]float64, len(trainDocs))
	for i, doc := range trainDocs {
		trainVectors[i] = tf.transform(doc)
	}

	nb := &nbClassifier{classIndex: make(map[string]int)}
	start := time.Now()
	if err := nb.fit(trainVectors, trainLabels, len(tf.vocab), *alpha); err != nil {
		log.Fatal(err)
	}
	log.Printf("training took %s", time.Since(start))

	correct := 0
	for i, text := range testTexts {
		tokens := tokenize(text)
		vec := tf.transform(tokens)
		predicted, _, _ := nb.predict(vec)
		if predicted == testLabels[i] {
			correct++
		}
	}
	log.Printf("accuracy: %.4f (%d/%d)", float64(correct)/float64(len(testTexts)), correct, len(testTexts))

	if err := saveModel(*modelOut, tf, nb); err != nil {
		log.Fatal(err)
	}
	log.Printf("model saved to %s", *modelOut)
}
