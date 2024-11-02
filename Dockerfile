FROM golang:1.22-alpine AS builder

WORKDIR /build
COPY go.mod ./

COPY . .
RUN CGO_ENABLED=0 GOOS=linux go build -ldflags="-s -w" -o /router ./cmd/router

FROM scratch
COPY --from=builder /router /router
EXPOSE 8080
ENTRYPOINT ["/router"]
