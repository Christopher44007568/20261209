#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <errno.h>
#include <unistd.h>
#include <pthread.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <nmmintrin.h>
#endif

#define SD_MAGIC "STRDICT1"
#define SD_MAGIC_LEN 8u
#define SD_VERSION 1u
#define SD_ID_NONE 0u
#define SD_TABLE_EMPTY UINT32_MAX
#define SD_FLAG_ACTIVE 1u

typedef struct SD SD;
void sd_free(SD *dict);

typedef struct SDRecord {
    uint32_t id;
    uint32_t offset;
    uint32_t length;
    uint32_t version;
    uint32_t flags;
    uint32_t hash;
} SDRecord;

typedef struct SDStats {
    uint64_t allocations;
    uint64_t allocation_bytes;
    uint64_t lookup_probes;
    uint64_t hash_calls;
} SDStats;

typedef struct SD {
    uint32_t *table;
    uint32_t table_capacity;
    uint32_t table_mask;
    SDRecord *records;
    uint32_t record_count;
    uint32_t record_capacity;
    uint8_t *pool;
    uint32_t pool_used;
    uint32_t pool_capacity;
    uint32_t expected_tokens;
    SDStats stats;
} SD;

static void *sd_tracked_realloc(SD *dict, void *pointer, size_t size, size_t old_size) {
    void *result = realloc(pointer, size);
    if (result == NULL) {
        return NULL;
    }
    dict->stats.allocation_bytes += size - old_size;
    dict->stats.allocations += 1;
    return result;
}

static uint32_t sd_next_power_of_two(uint32_t value) {
    if (value < 8u) return 8u;
    uint32_t power = 1u;
    while (power < value) power <<= 1;
    return power;
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("sse4.2")))
static uint32_t sd_crc32c_hw(const uint8_t *data, size_t length) {
    uint32_t crc = UINT32_C(0xffffffff);
    while (length >= 8) {
        uint64_t word;
        memcpy(&word, data, sizeof(word));
        crc = (uint32_t)_mm_crc32_u64(crc, word);
        data += 8;
        length -= 8;
    }
    if (length >= 4) {
        uint32_t word;
        memcpy(&word, data, sizeof(word));
        crc = _mm_crc32_u32(crc, word);
        data += 4;
        length -= 4;
    }
    if (length >= 2) {
        uint16_t word;
        memcpy(&word, data, sizeof(word));
        crc = _mm_crc32_u16(crc, word);
        data += 2;
        length -= 2;
    }
    if (length) crc = _mm_crc32_u8(crc, *data);
    return crc ^ UINT32_C(0xffffffff);
}
#endif

static uint32_t sd_crc32c_fallback(const uint8_t *data, size_t length) {
    static uint32_t table[256];
    static int initialized = 0;
    if (!initialized) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t value = i;
            for (int bit = 0; bit < 8; ++bit) {
                value = (value & 1u) ? (UINT32_C(0x82f63b78) ^ (value >> 1)) : (value >> 1);
            }
            table[i] = value;
        }
        initialized = 1;
    }
    uint32_t crc = UINT32_C(0xffffffff);
    for (size_t i = 0; i < length; ++i) {
        crc = table[(crc ^ data[i]) & 0xffu] ^ (crc >> 8);
    }
    return crc ^ UINT32_C(0xffffffff);
}

static uint32_t sd_hash_bytes(const uint8_t *data, size_t length) {
#if defined(__x86_64__) || defined(_M_X64)
    static int has_sse42 = -1;
    if (has_sse42 < 0) has_sse42 = __builtin_cpu_supports("sse4.2") ? 1 : 0;
    if (has_sse42) return sd_crc32c_hw(data, length);
#endif
    return sd_crc32c_fallback(data, length);
}

static int sd_table_insert_slot(SD *dict, uint32_t record_index, uint32_t hash) {
    uint32_t position = hash & dict->table_mask;
    while (dict->table[position] != SD_TABLE_EMPTY) {
        if (dict->table[position] == record_index) return 0;
        position = (position + 1u) & dict->table_mask;
    }
    dict->table[position] = record_index;
    return 1;
}

static int sd_resize_table(SD *dict, uint32_t new_capacity) {
    if (new_capacity < 8u) new_capacity = 8u;
    uint32_t *new_table = (uint32_t *)calloc(new_capacity, sizeof(uint32_t));
    if (new_table == NULL) return -1;
    for (uint32_t i = 0; i < new_capacity; ++i) new_table[i] = SD_TABLE_EMPTY;
    uint32_t *old_table = dict->table;
    uint32_t old_capacity = dict->table_capacity;
    dict->table = new_table;
    dict->table_capacity = new_capacity;
    dict->table_mask = new_capacity - 1u;
    for (uint32_t i = 0; i < dict->record_count; ++i) {
        if (!sd_table_insert_slot(dict, i, dict->records[i].hash)) {
            dict->table = old_table;
            dict->table_capacity = old_capacity;
            dict->table_mask = old_capacity - 1u;
            free(new_table);
            return -1;
        }
    }
    free(old_table);
    dict->stats.allocation_bytes += (uint64_t)new_capacity * sizeof(uint32_t);
    dict->stats.allocations += 1;
    return 0;
}

static int sd_ensure_records(SD *dict) {
    if (dict->record_count < dict->record_capacity) return 0;
    uint32_t new_capacity = dict->record_capacity ? dict->record_capacity * 2u : 256u;
    if (new_capacity < dict->record_count + 1u) new_capacity = dict->record_count + 1u;
    SDRecord *new_records = (SDRecord *)sd_tracked_realloc(
        dict, dict->records, (size_t)new_capacity * sizeof(SDRecord),
        (size_t)dict->record_capacity * sizeof(SDRecord));
    if (new_records == NULL) return -1;
    dict->records = new_records;
    dict->record_capacity = new_capacity;
    return 0;
}

static int sd_ensure_pool(SD *dict, uint32_t needed) {
    if (needed <= dict->pool_capacity) return 0;
    uint32_t new_capacity = dict->pool_capacity ? dict->pool_capacity : 4096u;
    while (new_capacity < needed) {
        if (new_capacity > UINT32_MAX / 2u) {
            new_capacity = needed;
            break;
        }
        new_capacity *= 2u;
    }
    uint8_t *new_pool = (uint8_t *)sd_tracked_realloc(
        dict, dict->pool, new_capacity, dict->pool_capacity);
    if (new_pool == NULL) return -1;
    dict->pool = new_pool;
    dict->pool_capacity = new_capacity;
    return 0;
}

SD *sd_new(uint32_t expected_tokens) {
    SD *dict = (SD *)calloc(1, sizeof(SD));
    if (dict == NULL) return NULL;
    dict->expected_tokens = expected_tokens;
    uint32_t wanted = expected_tokens ? expected_tokens * 2u : 256u;
    if (wanted < expected_tokens) wanted = UINT32_MAX;
    dict->table_capacity = sd_next_power_of_two(wanted);
    dict->table_mask = dict->table_capacity - 1u;
    dict->table = (uint32_t *)calloc(dict->table_capacity, sizeof(uint32_t));
    if (dict->table == NULL) { sd_free(dict); return NULL; }
    for (uint32_t i = 0; i < dict->table_capacity; ++i) dict->table[i] = SD_TABLE_EMPTY;
    dict->stats.allocation_bytes = sizeof(SD) + (uint64_t)dict->table_capacity * sizeof(uint32_t);
    dict->stats.allocations = 2;
    return dict;
}

void sd_free(SD *dict) {
    if (dict == NULL) return;
    free(dict->table);
    free(dict->records);
    free(dict->pool);
    free(dict);
}

void sd_free(SD *dict);

static SDRecord *sd_find_record(SD *dict, const uint8_t *key, uint32_t length, uint32_t hash, uint32_t *slot_out) {
    uint32_t position = hash & dict->table_mask;
    while (dict->table[position] != SD_TABLE_EMPTY) {
        uint32_t index = dict->table[position];
        SDRecord *record = &dict->records[index];
        if (record->hash == hash && record->length == length &&
            memcmp(dict->pool + record->offset, key, length) == 0) {
            if (slot_out != NULL) *slot_out = position;
            return record;
        }
        position = (position + 1u) & dict->table_mask;
    }
    if (slot_out != NULL) *slot_out = position;
    return NULL;
}

int sd_add_bytes(SD *dict, const uint8_t *key, size_t length,
                 uint32_t *out_id, uint32_t *out_version, int *out_created) {
    if (dict == NULL || key == NULL || length > UINT32_MAX) return -1;
    uint32_t key_length = (uint32_t)length;
    uint32_t hash = sd_hash_bytes(key, length);
    SDRecord *existing = sd_find_record(dict, key, key_length, hash, NULL);
    if (existing != NULL) {
        if ((existing->flags & SD_FLAG_ACTIVE) == 0) {
            existing->flags |= SD_FLAG_ACTIVE;
            existing->version += 1u;
        }
        if (out_id != NULL) *out_id = existing->id;
        if (out_version != NULL) *out_version = existing->version;
        if (out_created != NULL) *out_created = 0;
        return 0;
    }

    if ((uint64_t)(dict->record_count + 1u) * 10u > (uint64_t)dict->table_capacity * 7u) {
        if (sd_resize_table(dict, sd_next_power_of_two(dict->table_capacity * 2u)) != 0) return -2;
    }
    if (sd_ensure_records(dict) != 0 || sd_ensure_pool(dict, dict->pool_used + key_length) != 0) return -2;

    uint32_t record_index = dict->record_count;
    uint32_t offset = dict->pool_used;
    memcpy(dict->pool + offset, key, key_length);
    dict->pool_used += key_length;

    SDRecord *record = &dict->records[record_index];
    record->id = record_index + 1u;
    record->offset = offset;
    record->length = key_length;
    record->version = 1u;
    record->flags = SD_FLAG_ACTIVE;
    record->hash = hash;
    dict->record_count += 1u;
    if (sd_table_insert_slot(dict, record_index, hash) == 0) return -3;

    dict->stats.allocation_bytes += (uint64_t)sizeof(SDRecord) + key_length;
    if (out_id != NULL) *out_id = record->id;
    if (out_version != NULL) *out_version = record->version;
    if (out_created != NULL) *out_created = 1;
    return 0;
}

static int sd_lookup_internal(SD *dict, const uint8_t *key, size_t length,
                              uint32_t *out_id, uint32_t *out_version, uint32_t *out_flags) {
    if (dict == NULL || key == NULL || length > UINT32_MAX) return -1;
    uint32_t key_length = (uint32_t)length;
    uint32_t hash = sd_hash_bytes(key, length);
    SDRecord *record = sd_find_record(dict, key, key_length, hash, NULL);
    if (record == NULL) return 1;
    if (out_id != NULL) *out_id = record->id;
    if (out_version != NULL) *out_version = record->version;
    if (out_flags != NULL) *out_flags = record->flags;
    return 0;
}

int sd_lookup_bytes(SD *dict, const uint8_t *key, size_t length,
                    uint32_t *out_id, uint32_t *out_version, uint32_t *out_flags) {
    return sd_lookup_internal(dict, key, length, out_id, out_version, out_flags);
}

int sd_delete_bytes(SD *dict, const uint8_t *key, size_t length, int *out_changed) {
    if (dict == NULL || key == NULL || length > UINT32_MAX) return -1;
    uint32_t hash = sd_hash_bytes(key, length);
    SDRecord *record = sd_find_record(dict, key, (uint32_t)length, hash, NULL);
    if (record == NULL) {
        if (out_changed != NULL) *out_changed = 0;
        return 1;
    }
    if ((record->flags & SD_FLAG_ACTIVE) != 0) {
        record->flags &= ~SD_FLAG_ACTIVE;
        record->version += 1u;
        if (out_changed != NULL) *out_changed = 1;
    } else if (out_changed != NULL) {
        *out_changed = 0;
    }
    return 0;
}

int sd_get_text(SD *dict, uint32_t id, const uint8_t **out_data, uint32_t *out_length,
                uint32_t *out_version, uint32_t *out_flags) {
    if (dict == NULL || id == SD_ID_NONE || id > dict->record_count) return -1;
    SDRecord *record = &dict->records[id - 1u];
    if (out_data != NULL) *out_data = dict->pool + record->offset;
    if (out_length != NULL) *out_length = record->length;
    if (out_version != NULL) *out_version = record->version;
    if (out_flags != NULL) *out_flags = record->flags;
    return 0;
}

typedef struct SDIDBuffer {
    uint32_t *ids;
    size_t count;
    size_t capacity;
    uint64_t checksum;
} SDIDBuffer;

void sd_id_buffer_free(SDIDBuffer *buffer) {
    if (buffer == NULL) return;
    free(buffer->ids);
    free(buffer);
}

static uint64_t sd_mix_id_checksum(uint64_t checksum, uint32_t id) {
    checksum ^= (uint64_t)id + UINT64_C(0x9e3779b97f4a7c15);
    checksum *= UINT64_C(0xbf58476d1ce4e5b9);
    checksum = (checksum ^ (checksum >> 30)) * UINT64_C(0x94d049bb133111eb);
    return checksum ^ (checksum >> 31);
}

static int sd_resolve_stream_token(SD *dict, const uint8_t *token, uint32_t length,
                                   int create, uint32_t *out_id) {
    if (create) {
        return sd_add_bytes(dict, token, length, out_id, NULL, NULL);
    }
    int rc = sd_lookup_internal(dict, token, length, out_id, NULL, NULL);
    return rc == 0 ? 0 : (rc == 1 ? 1 : -1);
}

SDIDBuffer *sd_encode_range_alloc(SD *dict, const uint8_t *data, size_t begin, size_t end,
                                  uint8_t separator, int create, int keep_empty,
                                  size_t initial_capacity);

SDIDBuffer *sd_encode_stream_alloc(SD *dict, const uint8_t *data, size_t length,
                                   uint8_t separator, int create, int keep_empty) {
    return sd_encode_range_alloc(dict, data, 0, length, separator, create, keep_empty, 0);
}

SDIDBuffer *sd_encode_range_alloc(SD *dict, const uint8_t *data, size_t begin, size_t end,
                                  uint8_t separator, int create, int keep_empty,
                                  size_t initial_capacity) {
    if (dict == NULL || data == NULL || begin > end) return NULL;
    SDIDBuffer *buffer = (SDIDBuffer *)calloc(1, sizeof(SDIDBuffer));
    if (buffer == NULL) return NULL;
    buffer->checksum = UINT64_C(0x9e3779b97f4a7c15);
    buffer->capacity = initial_capacity ? initial_capacity : 1024u;
    buffer->ids = (uint32_t *)malloc(buffer->capacity * sizeof(uint32_t));
    if (buffer->ids == NULL) { free(buffer); return NULL; }

    size_t start = begin;
    for (size_t index = begin; index < end; ++index) {
        if (data[index] != separator) continue;
        size_t token_end = index;
        if (token_end > start && data[token_end - 1] == '\r') --token_end;
        uint32_t token_length = (uint32_t)(token_end - start);
        if (token_length == 0 && !keep_empty) { start = index + 1; continue; }
        if (buffer->count == buffer->capacity) {
            size_t new_capacity = buffer->capacity * 2u;
            uint32_t *new_ids = (uint32_t *)realloc(buffer->ids, new_capacity * sizeof(uint32_t));
            if (new_ids == NULL) { sd_id_buffer_free(buffer); return NULL; }
            buffer->ids = new_ids;
            buffer->capacity = new_capacity;
        }
        uint32_t identifier = SD_ID_NONE;
        int rc = sd_resolve_stream_token(dict, data + start, token_length, create, &identifier);
        if (rc != 0) { sd_id_buffer_free(buffer); return NULL; }
        buffer->ids[buffer->count++] = identifier;
        buffer->checksum += (uint64_t)identifier + UINT64_C(0x9e3779b97f4a7c15);
        start = index + 1;
    }
    if (start < end) {
        size_t token_end = end;
        if (token_end > start && data[token_end - 1] == '\r') --token_end;
        uint32_t token_length = (uint32_t)(token_end - start);
        if (token_length > 0 || keep_empty) {
            if (buffer->count == buffer->capacity) {
                size_t new_capacity = buffer->capacity * 2u;
                uint32_t *new_ids = (uint32_t *)realloc(buffer->ids, new_capacity * sizeof(uint32_t));
                if (new_ids == NULL) { sd_id_buffer_free(buffer); return NULL; }
                buffer->ids = new_ids;
                buffer->capacity = new_capacity;
            }
            uint32_t identifier = SD_ID_NONE;
            int rc = sd_resolve_stream_token(dict, data + start, token_length, create, &identifier);
            if (rc != 0) { sd_id_buffer_free(buffer); return NULL; }
            buffer->ids[buffer->count++] = identifier;
            buffer->checksum += (uint64_t)identifier + UINT64_C(0x9e3779b97f4a7c15);
        }
    }
    return buffer;
}

int sd_encode_stream_into(SD *dict, const uint8_t *data, size_t length,
                         uint8_t separator, int create, int keep_empty,
                         uint32_t *output, size_t output_capacity,
                         size_t *out_count, uint64_t *out_checksum) {
    if (dict == NULL || data == NULL || output == NULL) return -1;
    size_t count = 0;
    uint64_t checksum = UINT64_C(0x9e3779b97f4a7c15);
    size_t start = 0;
    for (size_t index = 0; index < length; ++index) {
        if (data[index] != separator) continue;
        size_t end = index;
        if (end > start && data[end - 1] == '\r') --end;
        uint32_t token_length = (uint32_t)(end - start);
        if (token_length == 0 && !keep_empty) {
            start = index + 1;
            continue;
        }
        if (count == output_capacity) {
            if (out_count != NULL) *out_count = count;
            return -5;
        }
        uint32_t id = SD_ID_NONE;
        int rc = sd_resolve_stream_token(dict, data + start, token_length, create, &id);
        if (rc != 0) {
            if (out_count != NULL) *out_count = count;
            return rc == 1 ? 2 : -2;
        }
        output[count++] = id;
        if (out_checksum != NULL) checksum = sd_mix_id_checksum(checksum, id);
        start = index + 1;
    }
    if (start < length) {
        size_t end = length;
        if (end > start && data[end - 1] == '\r') --end;
        uint32_t token_length = (uint32_t)(end - start);
        if (token_length > 0 || keep_empty) {
            if (count == output_capacity) {
                if (out_count != NULL) *out_count = count;
                return -5;
            }
            uint32_t id = SD_ID_NONE;
            int rc = sd_resolve_stream_token(dict, data + start, token_length, create, &id);
            if (rc != 0) {
                if (out_count != NULL) *out_count = count;
                return rc == 1 ? 2 : -2;
            }
            output[count++] = id;
            if (out_checksum != NULL) checksum = sd_mix_id_checksum(checksum, id);
        }
    }
    if (out_count != NULL) *out_count = count;
    if (out_checksum != NULL) *out_checksum = checksum;
    return 0;
}

uint64_t sd_id_buffer_checksum(const SDIDBuffer *buffer) {
    return buffer == NULL ? 0 : buffer->checksum;
}

const uint32_t *sd_id_buffer_data(const SDIDBuffer *buffer) {
    return buffer == NULL ? NULL : buffer->ids;
}

size_t sd_id_buffer_count(const SDIDBuffer *buffer) {
    return buffer == NULL ? 0 : buffer->count;
}

static int sd_write_u32(FILE *file, uint32_t value) {
    uint8_t bytes[4] = {
        (uint8_t)(value & 0xffu),
        (uint8_t)((value >> 8) & 0xffu),
        (uint8_t)((value >> 16) & 0xffu),
        (uint8_t)((value >> 24) & 0xffu)
    };
    return fwrite(bytes, 1, sizeof(bytes), file) == sizeof(bytes) ? 0 : -1;
}

static int sd_read_u32(FILE *file, uint32_t *value) {
    uint8_t bytes[4];
    if (fread(bytes, 1, sizeof(bytes), file) != sizeof(bytes)) return -1;
    *value = (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
             ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
    return 0;
}

int sd_save(const SD *dict, const char *path) {
    if (dict == NULL || path == NULL) return -1;
    FILE *file = fopen(path, "wb");
    if (file == NULL) return -1;
    int rc = 0;
    if (fwrite(SD_MAGIC, 1, SD_MAGIC_LEN, file) != SD_MAGIC_LEN) rc = -2;
    if (rc == 0 && sd_write_u32(file, SD_VERSION) != 0) rc = -2;
    if (rc == 0 && sd_write_u32(file, dict->record_count) != 0) rc = -2;
    if (rc == 0 && sd_write_u32(file, dict->pool_used) != 0) rc = -2;
    if (rc == 0 && sd_write_u32(file, dict->table_capacity) != 0) rc = -2;
    if (rc == 0 && sd_write_u32(file, 0) != 0) rc = -2;
    for (uint32_t i = 0; rc == 0 && i < dict->record_count; ++i) {
        const SDRecord *record = &dict->records[i];
        if (sd_write_u32(file, record->id) || sd_write_u32(file, record->offset) ||
            sd_write_u32(file, record->length) || sd_write_u32(file, record->version) ||
            sd_write_u32(file, record->flags) || sd_write_u32(file, record->hash)) {
            rc = -2;
        }
    }
    if (rc == 0 && dict->pool_used &&
        fwrite(dict->pool, 1, dict->pool_used, file) != dict->pool_used) rc = -2;
    if (rc == 0) {
        fflush(file);
        if (fsync(fileno(file)) != 0) rc = -3;
    }
    if (fclose(file) != 0 && rc == 0) rc = -2;
    return rc;
}

SD *sd_load(const char *path) {
    if (path == NULL) return NULL;
    FILE *file = fopen(path, "rb");
    if (file == NULL) return NULL;
    char magic[SD_MAGIC_LEN];
    uint32_t version = 0, record_count = 0, pool_used = 0, table_capacity = 0, reserved = 0;
    int failed = (fread(magic, 1, SD_MAGIC_LEN, file) != SD_MAGIC_LEN ||
                  memcmp(magic, SD_MAGIC, SD_MAGIC_LEN) != 0 ||
                  sd_read_u32(file, &version) != 0 || version != SD_VERSION ||
                  sd_read_u32(file, &record_count) != 0 ||
                  sd_read_u32(file, &pool_used) != 0 ||
                  sd_read_u32(file, &table_capacity) != 0 ||
                  sd_read_u32(file, &reserved) != 0);
    if (failed || record_count == 0) { fclose(file); return NULL; }

    SD *dict = sd_new(record_count);
    if (dict == NULL) { fclose(file); return NULL; }
    for (uint32_t i = 0; i < record_count; ++i) {
        if (sd_ensure_records(dict) != 0) break;
        SDRecord *record = &dict->records[i];
        if (sd_read_u32(file, &record->id) || sd_read_u32(file, &record->offset) ||
            sd_read_u32(file, &record->length) || sd_read_u32(file, &record->version) ||
            sd_read_u32(file, &record->flags) || sd_read_u32(file, &record->hash)) {
            failed = 1;
            break;
        }
        if (record->id != i + 1u ||
            (uint64_t)record->offset + record->length > (uint64_t)pool_used ||
            (record->flags & ~SD_FLAG_ACTIVE) != 0) {
            failed = 1;
            break;
        }
    }
    if (!failed && sd_ensure_pool(dict, pool_used) != 0) failed = 1;
    if (!failed && pool_used && fread(dict->pool, 1, pool_used, file) != pool_used) failed = 1;
    if (fclose(file) != 0) failed = 1;
    if (failed) { sd_free(dict); return NULL; }

    dict->record_count = record_count;
    dict->pool_used = pool_used;
    uint32_t rebuilt_capacity = sd_next_power_of_two(record_count * 2u);
    if (sd_resize_table(dict, rebuilt_capacity) != 0) { sd_free(dict); return NULL; }
    return dict;
}

typedef struct SDMemoryStats {
    uint64_t table_bytes;
    uint64_t record_bytes;
    uint64_t pool_capacity_bytes;
    uint64_t dictionary_bytes;
    uint32_t table_capacity;
    uint32_t record_count;
    uint32_t record_capacity;
    uint32_t pool_used;
    uint32_t pool_capacity;
} SDMemoryStats;

int sd_memory_stats(const SD *dict, SDMemoryStats *stats) {
    if (dict == NULL || stats == NULL) return -1;
    memset(stats, 0, sizeof(*stats));
    stats->table_bytes = (uint64_t)dict->table_capacity * sizeof(uint32_t);
    stats->record_bytes = (uint64_t)dict->record_capacity * sizeof(SDRecord);
    stats->pool_capacity_bytes = dict->pool_capacity;
    stats->dictionary_bytes = sizeof(SD) + stats->table_bytes + stats->record_bytes + stats->pool_capacity_bytes;
    stats->table_capacity = dict->table_capacity;
    stats->record_count = dict->record_count;
    stats->record_capacity = dict->record_capacity;
    stats->pool_used = dict->pool_used;
    stats->pool_capacity = dict->pool_capacity;
    return 0;
}

uint32_t sd_record_count(const SD *dict) { return dict == NULL ? 0 : dict->record_count; }
uint32_t sd_pool_used(const SD *dict) { return dict == NULL ? 0 : dict->pool_used; }
uint32_t sd_table_capacity(const SD *dict) { return dict == NULL ? 0 : dict->table_capacity; }

typedef struct SDParallelTask {
    SD *dict;
    const uint8_t *data;
    size_t begin;
    size_t end;
    uint8_t separator;
    int keep_empty;
    SDIDBuffer *buffer;
} SDParallelTask;

static void *sd_parallel_worker(void *argument) {
    SDParallelTask *task = (SDParallelTask *)argument;
    task->buffer = sd_encode_range_alloc(
        task->dict, task->data, task->begin, task->end, task->separator,
        0, task->keep_empty, 0
    );
    return task->buffer == NULL ? (void *)1 : NULL;
}

int sd_encode_stream_parallel(SD *dict, const uint8_t *data, size_t length,
                              uint8_t separator, int keep_empty,
                              uint32_t *output, size_t output_capacity,
                              size_t *out_count, unsigned requested_workers) {
    if (dict == NULL || data == NULL || output == NULL) return -1;
    if (requested_workers <= 1u) {
        return sd_encode_stream_into(dict, data, length, separator, 0, keep_empty,
                                     output, output_capacity, out_count, NULL);
    }
    unsigned workers = requested_workers > 64u ? 64u : requested_workers;
    size_t *splits = (size_t *)malloc((workers + 1u) * sizeof(size_t));
    pthread_t *threads = (pthread_t *)malloc(workers * sizeof(pthread_t));
    SDParallelTask *tasks = (SDParallelTask *)calloc(workers, sizeof(SDParallelTask));
    if (splits == NULL || threads == NULL || tasks == NULL) {
        free(splits); free(threads); free(tasks);
        return -2;
    }

    splits[0] = 0;
    for (unsigned worker = 1; worker < workers; ++worker) {
        size_t cut = (size_t)worker * length / workers;
        const uint8_t *newline = memchr(data + cut, separator, length - cut);
        splits[worker] = newline == NULL ? length : (size_t)(newline - data) + 1u;
    }
    splits[workers] = length;

    int thread_failed = 0;
    unsigned created = 0;
    for (unsigned worker = 0; worker < workers; ++worker) {
        tasks[worker].dict = dict;
        tasks[worker].data = data;
        tasks[worker].begin = splits[worker];
        tasks[worker].end = splits[worker + 1u];
        tasks[worker].separator = separator;
        tasks[worker].keep_empty = keep_empty;
        if (pthread_create(&threads[worker], NULL, sd_parallel_worker, &tasks[worker]) != 0) {
            thread_failed = 1;
            break;
        }
        created += 1;
    }
    if (thread_failed) {
        for (unsigned worker = 0; worker < created; ++worker) {
            pthread_join(threads[worker], NULL);
            if (tasks[worker].buffer != NULL) sd_id_buffer_free(tasks[worker].buffer);
        }
        free(splits); free(threads); free(tasks);
        return -3;
    }

    for (unsigned worker = 0; worker < workers; ++worker) {
        void *result = NULL;
        pthread_join(threads[worker], &result);
        if (result != NULL || tasks[worker].buffer == NULL) thread_failed = 1;
    }
    if (thread_failed) {
        for (unsigned worker = 0; worker < workers; ++worker) {
            if (tasks[worker].buffer != NULL) sd_id_buffer_free(tasks[worker].buffer);
        }
        free(splits); free(threads); free(tasks);
        return -4;
    }

    size_t total = 0;
    for (unsigned worker = 0; worker < workers; ++worker) {
        total += tasks[worker].buffer->count;
    }
    if (total > output_capacity) {
        for (unsigned worker = 0; worker < workers; ++worker) sd_id_buffer_free(tasks[worker].buffer);
        free(splits); free(threads); free(tasks);
        if (out_count != NULL) *out_count = total;
        return -5;
    }

    size_t offset = 0;
    for (unsigned worker = 0; worker < workers; ++worker) {
        size_t count = tasks[worker].buffer->count;
        if (count) memcpy(output + offset, tasks[worker].buffer->ids, count * sizeof(uint32_t));
        offset += count;
        sd_id_buffer_free(tasks[worker].buffer);
    }
    if (out_count != NULL) *out_count = total;
    free(splits); free(threads); free(tasks);
    return 0;
}
