.PHONY: build train test bench lint clean docker download-data

BINARY=bin/router

build:
	@mkdir -p bin
	go build -ldflags="-s -w" -o $(BINARY) ./cmd/router
	go build -ldflags="-s -w" -o bin/train ./cmd/train

test:
	go test -v -race ./...

bench:
	go test -bench=. -benchmem ./...

lint:
	golangci-lint run ./...

clean:
	rm -rf bin/ model.bin

docker:
	docker build -t go-text-router:latest .

download-data:
	@mkdir -p data
	@echo "Download AG News from https://huggingface.co/datasets/ag_news"
	@echo "Place train.csv as data/ag_news_train.csv"
	@echo "Expected CSV format: class_index,title,description"

train:
	go run ./cmd/train --data data/ag_news_train.csv --out model.bin

.DEFAULT_GOAL := build
