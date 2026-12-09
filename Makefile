.PHONY: fmt test race vet bench check

fmt:
	gofmt -w tp cmd

test:
	go test ./... -count=1

race:
	go test -race ./... -count=1

vet:
	go vet ./...

bench:
	go run ./cmd/tpbench -iters 3

check:
	./scripts/check.sh
