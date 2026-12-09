package pipeline

import "sync"

// waitGroup is an alias kept as a named type so stage shutdown code reads
// distinctly and can be swapped later without touching call sites.
type waitGroup = sync.WaitGroup
