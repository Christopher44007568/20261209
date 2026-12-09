package httpapi

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strconv"
	"strings"

	"rankingaggregator"
)

const defaultMaxBodyBytes = 64 << 20

// Options bounds request parsing for the HTTP adapter.
type Options struct {
	MaxBodyBytes int64
}

type updateRequest struct {
	Version    uint64              `json:"version"`
	Candidates []ranking.Candidate `json:"candidates"`
	Missing    bool                `json:"missing"`
}

type apiError struct {
	Error string `json:"error"`
	Code  string `json:"code"`
}

// NewHandler returns the JSON HTTP adapter for an aggregator. A client submits
// the same shard path with increasing versions; queries are served from one
// atomic snapshot and never wait for a slow shard.
func NewHandler(aggregator *ranking.Aggregator, options Options) http.Handler {
	if options.MaxBodyBytes <= 0 {
		options.MaxBodyBytes = defaultMaxBodyBytes
	}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/shards/{shardID}", func(w http.ResponseWriter, r *http.Request) {
		handleUpdate(w, r, aggregator, options.MaxBodyBytes)
	})
	mux.HandleFunc("GET /v1/top", func(w http.ResponseWriter, r *http.Request) {
		handleTop(w, r, aggregator)
	})
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
	})
	return mux
}

func handleUpdate(w http.ResponseWriter, r *http.Request, aggregator *ranking.Aggregator, limit int64) {
	w.Header().Set("Cache-Control", "no-store")
	shardID := strings.TrimSpace(r.PathValue("shardID"))
	if shardID == "" {
		writeError(w, http.StatusBadRequest, "invalid_shard", "shard id is required")
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, limit)
	decoder := json.NewDecoder(r.Body)
	var request updateRequest
	if err := decoder.Decode(&request); err != nil {
		writeError(w, http.StatusBadRequest, "invalid_json", err.Error())
		return
	}
	var trailing any
	if err := decoder.Decode(&trailing); err != io.EOF {
		writeError(w, http.StatusBadRequest, "invalid_json", "request must contain exactly one JSON object")
		return
	}

	err := aggregator.Submit(ranking.ShardUpdate{
		ShardID:    shardID,
		Version:    request.Version,
		Candidates: request.Candidates,
		Missing:    request.Missing,
	})
	if err != nil {
		status, code := mapError(err)
		writeError(w, status, code, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"accepted": true,
		"shard_id": shardID,
		"version":  request.Version,
	})
}

func handleTop(w http.ResponseWriter, r *http.Request, aggregator *ranking.Aggregator) {
	w.Header().Set("Cache-Control", "no-store")
	k := 0
	if raw := r.URL.Query().Get("k"); raw != "" {
		parsed, err := strconv.Atoi(raw)
		if err != nil || parsed < 0 {
			writeError(w, http.StatusBadRequest, "invalid_k", "k must be a non-negative integer")
			return
		}
		k = parsed
	}
	snapshot, err := aggregator.Snapshot(k)
	if err != nil {
		status, code := mapError(err)
		writeError(w, status, code, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, snapshot)
}

func mapError(err error) (int, string) {
	switch {
	case errors.Is(err, ranking.ErrStaleVersion):
		return http.StatusConflict, "stale_version"
	case errors.Is(err, ranking.ErrInvalidCandidate):
		return http.StatusUnprocessableEntity, "invalid_candidate"
	case errors.Is(err, ranking.ErrInvalidShard):
		return http.StatusBadRequest, "invalid_shard"
	default:
		return http.StatusBadRequest, "invalid_request"
	}
}

func writeError(w http.ResponseWriter, status int, code, message string) {
	writeJSON(w, status, apiError{Error: message, Code: code})
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	encoder := json.NewEncoder(w)
	encoder.SetEscapeHTML(false)
	_ = encoder.Encode(value)
}
