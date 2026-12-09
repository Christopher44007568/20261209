package httpapi

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"rankingaggregator"
)

func testServer(t *testing.T, config ranking.Config, options Options) *httptest.Server {
	t.Helper()
	aggregator, err := ranking.NewAggregator(config)
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(NewHandler(aggregator, options))
	t.Cleanup(server.Close)
	return server
}

func postUpdate(t *testing.T, baseURL, shardID, body string) *http.Response {
	t.Helper()
	request, err := http.NewRequest(http.MethodPost,
		baseURL+"/v1/shards/"+shardID, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	request.Header.Set("Content-Type", "application/json")
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = response.Body.Close() })
	return response
}

func decodeSnapshot(t *testing.T, response *http.Response) ranking.MergeSnapshot {
	t.Helper()
	if response.StatusCode != http.StatusOK {
		payload, _ := io.ReadAll(response.Body)
		t.Fatalf("status %d: %s", response.StatusCode, payload)
	}
	var snapshot ranking.MergeSnapshot
	if err := json.NewDecoder(response.Body).Decode(&snapshot); err != nil {
		t.Fatal(err)
	}
	return snapshot
}

func TestHTTPIngestAndQuery(t *testing.T) {
	server := testServer(t, ranking.Config{
		DefaultTopK:    3,
		ExpectedShards: []string{"a", "b", "c"},
	}, Options{})

	response := postUpdate(t, server.URL, "a", `{
		"version": 7,
		"candidates": [
			{"doc_id":"x","score":4.5,"tie_id":"10"},
			{"doc_id":"x","score":5.5,"tie_id":"10"},
			{"doc_id":"y","score":4.5,"tie_id":"11"}
		]
	}`)
	if response.StatusCode != http.StatusOK {
		payload, _ := io.ReadAll(response.Body)
		t.Fatalf("ingest status %d: %s", response.StatusCode, payload)
	}

	response = postUpdate(t, server.URL, "b", `{"version":2,"missing":true}`)
	if response.StatusCode != http.StatusOK {
		t.Fatalf("missing status: %d", response.StatusCode)
	}

	topResponse, err := http.Get(server.URL + "/v1/top")
	if err != nil {
		t.Fatal(err)
	}
	defer topResponse.Body.Close()
	snapshot := decodeSnapshot(t, topResponse)
	if snapshot.Complete {
		t.Fatal("pending shard c must make snapshot incomplete")
	}
	if len(snapshot.Top) != 2 || snapshot.Top[0].DocumentID != "x" {
		t.Fatalf("unexpected top: %+v", snapshot.Top)
	}
	if snapshot.Top[0].Score != 5.5 {
		t.Fatalf("duplicate document was not deduplicated: %+v", snapshot.Top[0])
	}
	if snapshot.MissingShards[0] != "b" || snapshot.PendingShards[0] != "c" {
		t.Fatalf("shard states: missing=%v pending=%v",
			snapshot.MissingShards, snapshot.PendingShards)
	}
}

func TestHTTPStaleVersionReturnsConflict(t *testing.T) {
	server := testServer(t, ranking.Config{}, Options{})
	body := `{"version":9,"candidates":[{"doc_id":"new","score":9}]}`
	if response := postUpdate(t, server.URL, "s", body); response.StatusCode != http.StatusOK {
		t.Fatalf("new version status: %d", response.StatusCode)
	}

	old := `{"version":8,"candidates":[{"doc_id":"old","score":100}]}`
	response := postUpdate(t, server.URL, "s", old)
	if response.StatusCode != http.StatusConflict {
		t.Fatalf("stale status: got %d, want 409", response.StatusCode)
	}
	var apiErr apiError
	if err := json.NewDecoder(response.Body).Decode(&apiErr); err != nil {
		t.Fatal(err)
	}
	if apiErr.Code != "stale_version" {
		t.Fatalf("error code: %s", apiErr.Code)
	}

	topResponse, err := http.Get(server.URL + "/v1/top?k=1")
	if err != nil {
		t.Fatal(err)
	}
	defer topResponse.Body.Close()
	snapshot := decodeSnapshot(t, topResponse)
	if snapshot.Top[0].DocumentID != "new" {
		t.Fatalf("old HTTP update overwrote snapshot: %+v", snapshot.Top)
	}
}

func TestHTTPValidationAndHealth(t *testing.T) {
	server := testServer(t, ranking.Config{}, Options{MaxBodyBytes: 256})

	tests := []struct {
		name   string
		body   string
		status int
	}{
		{"malformed", `{`, http.StatusBadRequest},
		{"empty document", `{"candidates":[{"score":1}]}`, http.StatusUnprocessableEntity},
		{"missing with candidates", `{"missing":true,"candidates":[{"doc_id":"x","score":1}]}`,
			http.StatusUnprocessableEntity},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			response := postUpdate(t, server.URL, "s", test.body)
			if response.StatusCode != test.status {
				payload, _ := io.ReadAll(response.Body)
				t.Fatalf("status %d, want %d: %s",
					response.StatusCode, test.status, payload)
			}
		})
	}

	response, err := http.Get(server.URL + "/v1/top?k=-1")
	if err != nil {
		t.Fatal(err)
	}
	_ = response.Body.Close()
	if response.StatusCode != http.StatusBadRequest {
		t.Fatalf("negative k status: %d", response.StatusCode)
	}

	response, err = http.Get(server.URL + "/healthz")
	if err != nil {
		t.Fatal(err)
	}
	_ = response.Body.Close()
	if response.StatusCode != http.StatusOK {
		t.Fatalf("health status: %d", response.StatusCode)
	}
}
