// Command ipcinspect decodes an Arrow IPC stream from a file or stdin and
// prints a structural summary: schema, per-batch row/column counts and the
// first rows of every column. It never loads the whole file into memory.
package main

import (
	"flag"
	"fmt"
	"io"
	"os"

	"arrowipc"
)

func main() {
	maxRows := flag.Int("rows", 5, "number of sample rows to print per batch")
	flag.Parse()

	var in io.Reader
	if path := flag.Arg(0); path != "" && path != "-" {
		f, err := os.Open(path)
		if err != nil {
			fatal(err)
		}
		defer f.Close()
		in = f
	} else {
		in = os.Stdin
	}

	r, err := arrowipc.NewStreamReader(in)
	if err != nil {
		fatal(err)
	}

	fmt.Println("Schema:")
	for i, f := range r.Schema().Fields {
		fmt.Printf("  [%d] %s : %s nullable=%v\n", i, f.Name,
			arrowipc.TypeName(f.Type), f.Nullable)
	}

	batchNum := 0
	for {
		batch, err := r.Next()
		if err == arrowipc.ErrEOS || err == io.EOF {
			break
		}
		if err != nil {
			fatal(err)
		}
		batchNum++
		fmt.Printf("\nBatch %d: rows=%d columns=%d\n", batchNum, batch.Rows,
			len(batch.Columns))
		limit := batch.Rows
		if limit > *maxRows {
			limit = *maxRows
		}
		for ci, col := range batch.Columns {
			name := r.Schema().Fields[ci].Name
			fmt.Printf("  col %d %s (%s) nulls=%d sample:", ci, name,
				arrowipc.TypeName(col.Type), col.NullCount)
			for i := 0; i < limit; i++ {
				fmt.Printf(" %s", cellString(col, i))
			}
			fmt.Println()
		}
	}

	if trail := r.Trailing(); len(trail) > 0 {
		fmt.Printf("\nTrailing bytes after EOS: %d\n", len(trail))
	}
	fmt.Printf("\nDecoded %d batch(es); peak retained payload %d bytes\n",
		batchNum, r.MaxLiveBytes())
}

func cellString(a *arrowipc.Array, i int) string {
	if a.IsNull(i) {
		return "null"
	}
	switch a.Type.(type) {
	case arrowipc.BooleanType:
		return fmt.Sprintf("%v", a.Bool(i))
	case arrowipc.IntType:
		return fmt.Sprintf("%d", a.Int64(i))
	case arrowipc.FloatType:
		return fmt.Sprintf("%v", a.Float64(i))
	case arrowipc.Utf8Type, arrowipc.LargeUtf8Type:
		return string(a.View(i))
	case arrowipc.BinaryType, arrowipc.LargeBinaryType, arrowipc.FixedSizeBinaryType:
		return fmt.Sprintf("%x", a.View(i))
	default:
		return "<nested>"
	}
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, "ipcinspect:", err)
	os.Exit(1)
}
