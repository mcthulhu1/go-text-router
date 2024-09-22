package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"io"
	"log"
	"math/rand"
	"os"
	"time"

	"github.com/mcthulhu1/go-text-router/internal/classifier"
)

func main() {
	dataPath := flag.String("data", "data/ag_news_train.csv", "path to AG News CSV (class_index,title,description)")
	modelOut := flag.String("out", "model.bin", "output model path")
	alpha := flag.Float64("alpha", 1.0, "Laplace smoothing parameter")
	testSplit := flag.Float64("test-split", 0.2, "fraction of data for testing")
	seed := flag.Int64("seed", 7, "random seed for train/test split")
	flag.Parse()

	log.Printf("loading data from %s", *dataPath)
	texts, labels, err := loadAGNews(*dataPath)
	if err != nil {
		log.Fatalf("failed to load data: %v", err)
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

	clf := classifier.New()
	start := time.Now()
	if err := clf.Train(trainTexts, trainLabels, *alpha); err != nil {
		log.Fatalf("training failed: %v", err)
	}
	log.Printf("training took %s", time.Since(start))

	log.Println("evaluating on test set...")
	evaluate(clf, testTexts, testLabels)

	if err := clf.SaveModel(*modelOut); err != nil {
		log.Fatalf("failed to save model: %v", err)
	}
	log.Printf("model saved to %s", *modelOut)
}

// loadAGNews reads AG News CSV format: class_index,title,description
// class_index: 1=World, 2=Sports, 3=Business, 4=Sci/Tech
func loadAGNews(path string) ([]string, []string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, fmt.Errorf("open: %w", err)
	}
	defer f.Close()

	classNames := map[string]string{
		"1": "World",
		"2": "Sports",
		"3": "Business",
		"4": "Sci/Tech",
	}

	r := csv.NewReader(f)
	var texts, labels []string

	for {
		record, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, nil, fmt.Errorf("read csv: %w", err)
		}
		if len(record) < 3 {
			continue
		}

		classIdx := record[0]
		title := record[1]
		description := record[2]

		label, ok := classNames[classIdx]
		if !ok {
			continue
		}

		text := title
		if description != "" {
			text = title + " " + description
		}

		texts = append(texts, text)
		labels = append(labels, label)
	}

	return texts, labels, nil
}

func evaluate(clf *classifier.Classifier, texts, labels []string) {
	classes := clf.Classes()
	classIdx := make(map[string]int, len(classes))
	for i, c := range classes {
		classIdx[c] = i
	}

	n := len(classes)
	// Confusion matrix: [true][predicted]
	confusion := make([][]int, n)
	for i := range n {
		confusion[i] = make([]int, n)
	}

	correct := 0
	for i, text := range texts {
		pred := clf.Classify(text)
		trueIdx := classIdx[labels[i]]
		predIdx := classIdx[pred.Class]
		confusion[trueIdx][predIdx]++
		if pred.Class == labels[i] {
			correct++
		}
	}

	accuracy := float64(correct) / float64(len(texts))
	log.Printf("accuracy: %.4f (%d/%d)", accuracy, correct, len(texts))

	// Per-class metrics.
	fmt.Println()
	fmt.Printf("%-12s  %9s  %9s  %9s  %9s\n", "Class", "Precision", "Recall", "F1", "Support")
	fmt.Println("--------------------------------------------------------------")

	var macroP, macroR, macroF1 float64
	for i, class := range classes {
		tp := confusion[i][i]
		var fp, fn int
		for j := range n {
			if j != i {
				fp += confusion[j][i] // predicted i but true j
				fn += confusion[i][j] // true i but predicted j
			}
		}
		support := tp + fn

		var precision, recall, f1 float64
		if tp+fp > 0 {
			precision = float64(tp) / float64(tp+fp)
		}
		if tp+fn > 0 {
			recall = float64(tp) / float64(tp+fn)
		}
		if precision+recall > 0 {
			f1 = 2 * precision * recall / (precision + recall)
		}

		fmt.Printf("%-12s  %9.4f  %9.4f  %9.4f  %9d\n", class, precision, recall, f1, support)
		macroP += precision
		macroR += recall
		macroF1 += f1
	}

	macroP /= float64(n)
	macroR /= float64(n)
	macroF1 /= float64(n)
	fmt.Println("--------------------------------------------------------------")
	fmt.Printf("%-12s  %9.4f  %9.4f  %9.4f  %9d\n", "Macro avg", macroP, macroR, macroF1, len(texts))
}
