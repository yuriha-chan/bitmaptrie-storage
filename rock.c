#include <rocksdb/c.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t term; uint64_t key; } posting;
typedef struct {
    rocksdb_t *db;
    rocksdb_writeoptions_t *write;
    rocksdb_readoptions_t *read;
} backend;

static void check(char *err) {
    if (err) {
        fprintf(stderr, "RocksDB: %s\n", err);
        rocksdb_free(err);
        exit(2);
    }
}

backend *rock_open(const char *path) {
    rocksdb_options_t *opt = rocksdb_options_create();
    rocksdb_options_set_create_if_missing(opt, 1);
    rocksdb_options_set_compression(opt, rocksdb_snappy_compression);
    rocksdb_options_set_write_buffer_size(opt, 4 * 1024 * 1024);
    rocksdb_options_set_disable_auto_compactions(opt, 1);
    rocksdb_block_based_table_options_t *table = rocksdb_block_based_options_create();
    rocksdb_block_based_options_set_block_size(table, 4096);
    rocksdb_cache_t *cache = rocksdb_cache_create_lru(8 * 1024 * 1024);
    rocksdb_block_based_options_set_block_cache(table, cache);
    rocksdb_filterpolicy_t *bloom = rocksdb_filterpolicy_create_bloom_full(10.0);
    // The table options own bloom after set_filter_policy.
    rocksdb_block_based_options_set_filter_policy(table, bloom);
    rocksdb_options_set_block_based_table_factory(opt, table);
    char *err = NULL;
    rocksdb_t *db = rocksdb_open(opt, path, &err);
    check(err);
    rocksdb_options_destroy(opt);
    rocksdb_block_based_options_destroy(table);
    rocksdb_cache_destroy(cache);
    backend *result = malloc(sizeof(*result));
    if (!result) abort();
    result->db = db;
    result->write = rocksdb_writeoptions_create();
    rocksdb_writeoptions_set_sync(result->write, 1);
    result->read = rocksdb_readoptions_create();
    return result;
}

void rock_close(backend *b) {
    rocksdb_readoptions_destroy(b->read);
    rocksdb_writeoptions_destroy(b->write);
    rocksdb_close(b->db);
    free(b);
}

static void encode(unsigned char key[9], uint32_t term, uint64_t id) {
    key[0] = term;
    for (unsigned i = 0; i < 8; ++i) key[1+i] = (unsigned char)(id >> (56 - i*8));
}

void rock_insert(backend *b, const posting *args, size_t len) {
    rocksdb_writebatch_t *batch = rocksdb_writebatch_create();
    for (size_t i = 0; i < len; ++i) {
        unsigned char key[9];
        encode(key, args[i].term, args[i].key);
        rocksdb_writebatch_put(batch, (const char *)key, sizeof(key), "", 0);
    }
    char *err = NULL;
    rocksdb_write(b->db, b->write, batch, &err);
    rocksdb_writebatch_destroy(batch);
    check(err);
}

static int current(rocksdb_iterator_t *iter, uint32_t term, uint64_t *id) {
    if (!rocksdb_iter_valid(iter)) return 0;
    size_t len;
    const unsigned char *key = (const unsigned char *)rocksdb_iter_key(iter, &len);
    if (len != 9 || key[0] != term) return 0;
    *id = 0;
    for (unsigned i = 1; i < 9; ++i) *id = (*id << 8) | key[i];
    return 1;
}

static int seek(rocksdb_iterator_t *iter, uint32_t term, uint64_t target, uint64_t *id) {
    unsigned char key[9];
    encode(key, term, target);
    rocksdb_iter_seek_for_prev(iter, (const char *)key, sizeof(key));
    return current(iter, term, id);
}

static int lower_to(rocksdb_iterator_t *iter, uint32_t term, uint64_t target, uint64_t *id) {
    for (unsigned i = 0; i < 4; ++i) {
        rocksdb_iter_prev(iter);
        if (!current(iter, term, id)) return 0;
        if (*id <= target) return 1;
    }
    return seek(iter, term, target, id);
}

size_t rock_search(backend *b, uint32_t a, uint32_t c, uint64_t *out, size_t cap) {
    rocksdb_iterator_t *left = rocksdb_create_iterator(b->db, b->read);
    rocksdb_iterator_t *right = rocksdb_create_iterator(b->db, b->read);
    uint64_t x, y;
    size_t count = 0;
    int ok = seek(left, a, UINT64_MAX, &x) && seek(right, c, UINT64_MAX, &y);
    while (ok && count < cap) {
        if (x > y) {
            ok = lower_to(left, a, y, &x);
        } else if (y > x) {
            ok = lower_to(right, c, x, &y);
        } else {
            out[count++] = x;
            if (count == cap) break;
            rocksdb_iter_prev(left);
            rocksdb_iter_prev(right);
            ok = current(left, a, &x) && current(right, c, &y);
        }
    }
    char *err = NULL;
    rocksdb_iter_get_error(left, &err);
    check(err);
    rocksdb_iter_get_error(right, &err);
    check(err);
    rocksdb_iter_destroy(left);
    rocksdb_iter_destroy(right);
    return count;
}

void rock_flush(backend *b) {
    rocksdb_flushoptions_t *options = rocksdb_flushoptions_create();
    rocksdb_flushoptions_set_wait(options, 1);
    char *err = NULL;
    rocksdb_flush(b->db, options, &err);
    rocksdb_flushoptions_destroy(options);
    check(err);
}

void rock_compact(backend *b) {
    rocksdb_compact_range(b->db, NULL, 0, NULL, 0);
}
