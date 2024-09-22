package classifier

import (
	"encoding/gob"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
)

// NaiveBayes implements Multinomial Naive Bayes for text classification.
// It operates on TF-IDF sparse vectors.
type NaiveBayes struct {
	// classes is the ordered list of class labels.
	classes []string
	// classIndex maps class label -> index.
	classIndex map[string]int
	// logPrior[c] = log(P(class=c)).
	logPrior []float64
	// logLikelihood[c][feature] = log(P(feature|class=c)).
	// Laplace-smoothed to avoid zero probabilities.
	logLikelihood []map[int]float64
	// defaultLogLikelihood[c] = log(alpha / (totalWeight[c] + alpha*vocabSize))
	// Used for features not seen in class c during training.
	defaultLogLikelihood []float64
	// vocabSize for smoothing unseen features.
	vocabSize int
}

func NewNaiveBayes() *NaiveBayes {
	return &NaiveBayes{
		classIndex: make(map[string]int),
	}
}

// Fit trains the classifier on TF-IDF vectors with corresponding labels.
// alpha is the Laplace smoothing parameter (typically 1.0).
func (nb *NaiveBayes) Fit(vectors []map[int]float64, labels []string, vocabSize int, alpha float64) error {
	if len(vectors) != len(labels) {
		return fmt.Errorf("vectors and labels length mismatch: %d vs %d", len(vectors), len(labels))
	}
	if len(vectors) == 0 {
		return fmt.Errorf("empty training set")
	}
	if alpha <= 0 {
		return fmt.Errorf("alpha must be positive, got %f", alpha)
	}

	nb.vocabSize = vocabSize

	// Discover classes.
	classSet := make(map[string]struct{})
	for _, label := range labels {
		classSet[label] = struct{}{}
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

	nClasses := len(nb.classes)
	nb.logPrior = make([]float64, nClasses)
	nb.logLikelihood = make([]map[int]float64, nClasses)
	nb.defaultLogLikelihood = make([]float64, nClasses)

	// Accumulate feature weights per class.
	classFeatureSum := make([]map[int]float64, nClasses)
	classTotalWeight := make([]float64, nClasses)
	classCount := make([]int, nClasses)

	for i := range nClasses {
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

	// Compute log priors and log likelihoods.
	totalDocs := float64(len(labels))
	for ci := range nClasses {
		nb.logPrior[ci] = math.Log(float64(classCount[ci]) / totalDocs)

		denom := classTotalWeight[ci] + alpha*float64(vocabSize)
		nb.defaultLogLikelihood[ci] = math.Log(alpha / denom)

		nb.logLikelihood[ci] = make(map[int]float64, len(classFeatureSum[ci]))
		for feat, weight := range classFeatureSum[ci] {
			nb.logLikelihood[ci][feat] = math.Log((weight + alpha) / denom)
		}
	}

	return nil
}

type Prediction struct {
	Class      string
	Confidence float64
	Scores     map[string]float64
}

// Predict classifies a TF-IDF vector. Returns the best class and
// confidence (posterior probability via log-sum-exp normalization).
func (nb *NaiveBayes) Predict(vec map[int]float64) Prediction {
	logScores := make([]float64, len(nb.classes))

	for ci := range nb.classes {
		score := nb.logPrior[ci]
		for feat, weight := range vec {
			ll, ok := nb.logLikelihood[ci][feat]
			if !ok {
				ll = nb.defaultLogLikelihood[ci]
			}
			score += weight * ll
		}
		logScores[ci] = score
	}

	// Log-sum-exp for numerical stability.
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

	scores := make(map[string]float64, len(nb.classes))
	for i, c := range nb.classes {
		scores[c] = math.Exp(logScores[i] - logNorm)
	}

	return Prediction{
		Class:      nb.classes[bestIdx],
		Confidence: scores[nb.classes[bestIdx]],
		Scores:     scores,
	}
}

func (nb *NaiveBayes) Classes() []string {
	cp := make([]string, len(nb.classes))
	copy(cp, nb.classes)
	return cp
}

// --- Serialization ---

type nbModel struct {
	Classes              []string
	LogPrior             []float64
	LogLikelihood        []map[int]float64
	DefaultLogLikelihood []float64
	VocabSize            int
}

func (nb *NaiveBayes) Save(w io.Writer) error {
	m := nbModel{
		Classes:              nb.classes,
		LogPrior:             nb.logPrior,
		LogLikelihood:        nb.logLikelihood,
		DefaultLogLikelihood: nb.defaultLogLikelihood,
		VocabSize:            nb.vocabSize,
	}
	return gob.NewEncoder(w).Encode(m)
}

func (nb *NaiveBayes) Load(r io.Reader) error {
	var m nbModel
	if err := gob.NewDecoder(r).Decode(&m); err != nil {
		return fmt.Errorf("decode model: %w", err)
	}

	nb.classes = m.Classes
	nb.logPrior = m.LogPrior
	nb.logLikelihood = m.LogLikelihood
	nb.defaultLogLikelihood = m.DefaultLogLikelihood
	nb.vocabSize = m.VocabSize

	nb.classIndex = make(map[string]int, len(nb.classes))
	for i, c := range nb.classes {
		nb.classIndex[c] = i
	}
	return nil
}

func (nb *NaiveBayes) SaveToFile(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("create file: %w", err)
	}
	defer f.Close()
	return nb.Save(f)
}

func (nb *NaiveBayes) LoadFromFile(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("open file: %w", err)
	}
	defer f.Close()
	return nb.Load(f)
}
