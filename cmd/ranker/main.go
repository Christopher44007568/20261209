package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"rankingaggregator"
	"rankingaggregator/httpapi"
)

func main() {
	flag.Usage = usage
	var (
		address = flag.String("addr", ":8080", "HTTP listen address")
		topK    = flag.Int("k", 10, "default top-k for GET /v1/top")
		shards  = flag.String("shards", "", "comma-separated expected shard ids")
		maxBody = flag.Int64("max-body", 64<<20, "maximum request body bytes")
		verbose = flag.Bool("verbose", false, "enable debug logging")
	)
	flag.Parse()

	logLevel := slog.LevelInfo
	if *verbose {
		logLevel = slog.LevelDebug
	}
	logger := slog.New(slog.NewJSONHandler(os.Stderr, &slog.HandlerOptions{Level: logLevel}))

	expected := parseShards(*shards)
	aggregator, err := ranking.NewAggregator(ranking.Config{
		DefaultTopK:    *topK,
		ExpectedShards: expected,
	})
	if err != nil {
		logger.Error("invalid configuration", "error", err)
		os.Exit(2)
	}

	handler := httpapi.NewHandler(aggregator, httpapi.Options{MaxBodyBytes: *maxBody})
	server := &http.Server{
		Addr:              *address,
		Handler:           handler,
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       30 * time.Second,
		IdleTimeout:       60 * time.Second,
		MaxHeaderBytes:    1 << 20,
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		if err := server.Shutdown(shutdownCtx); err != nil {
			logger.Error("graceful shutdown failed", "error", err)
		}
	}()

	logger.Info("aggregator listening",
		"address", *address,
		"default_k", *topK,
		"expected_shards", len(expected),
	)
	if err := server.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
		logger.Error("server failed", "error", err)
		os.Exit(1)
	}
}

func parseShards(raw string) []string {
	if strings.TrimSpace(raw) == "" {
		return nil
	}
	parts := strings.Split(raw, ",")
	shards := make([]string, 0, len(parts))
	for _, part := range parts {
		if trimmed := strings.TrimSpace(part); trimmed != "" {
			shards = append(shards, trimmed)
		}
	}
	return shards
}

func usage() {
	fmt.Fprintln(flag.CommandLine.Output(), "ranker serves the distributed ranking aggregation HTTP API.")
	flag.PrintDefaults()
}
