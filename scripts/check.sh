#!/usr/bin/env sh
set -eu

cd "$(dirname "$0")/.."

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true

fmt_files=$(gofmt -l tp cmd)
if [ -n "$fmt_files" ]; then
	echo "gofmt violations:" >&2
	echo "$fmt_files" >&2
	exit 1
fi

go vet ./...
go test ./... -count=1
go test -race ./... -count=1
go run ./cmd/tpbench -iters 3
