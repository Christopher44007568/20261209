#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define GOLDEN 0x9E3779B97F4A7C15ULL

static inline uint64_t mix64(uint64_t value) {
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

static inline uint64_t initial_state(uint64_t seed, uint64_t resample_id) {
    uint64_t base = mix64(seed);
    uint64_t offset = (resample_id + 1ULL) * GOLDEN;
    return mix64(base + offset);
}

/*
 * Fill out[0:stop-start] with means for resamples [start, stop).
 * The sample array owns exactly sample_size finite doubles.
 */
int dr_resample_fill(
    const double *sample,
    uint64_t sample_size,
    uint64_t start,
    uint64_t stop,
    uint64_t seed,
    double *out
) {
    if (sample == NULL || out == NULL || sample_size == 0 || stop < start) {
        return 1;
    }

    uint64_t sample_count = sample_size;
    for (uint64_t resample_id = start; resample_id < stop; ++resample_id) {
        uint64_t state = initial_state(seed, resample_id);
        double total = 0.0;
        for (uint64_t item = 0; item < sample_count; ++item) {
            state += GOLDEN;
            uint64_t random_value = mix64(state);
            total += sample[random_value % sample_count];
        }
        out[resample_id - start] = total / (double)sample_count;
    }
    return 0;
}

static int compare_doubles(const void *left, const void *right) {
    double a = *(const double *)left;
    double b = *(const double *)right;
    return (a > b) - (a < b);
}

void dr_sort_doubles(double *values, uint64_t count) {
    if (values == NULL || count < 2) {
        return;
    }
    qsort(values, (size_t)count, sizeof(double), compare_doubles);
}
