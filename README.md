# bitmaptrie-storage

A file-backed bitmap trie for ordered Boolean queries over sets of 64-bit document IDs. It supports durable incremental inserts, two-set intersections, and bounded AND/OR queries in disjunctive normal form (DNF).

## Usage

The library requires Rust 1.89 or later on Unix. Build and run its tests with `cargo test`.

```rust
use bitmaptrie_storage::{Order, Storage};

fn main() -> std::io::Result<()> {
    let mut index = Storage::create("example-index", 3)?;
    index.insert_batch([(0, 100), (1, 100), (1, 200), (2, 300)])?;

    let mut ids = [0; 16];
    let count = index.intersection(0, 1, Order::Descending, &mut ids)?;
    assert_eq!(&ids[..count], &[100]);

    // (set 0 AND set 1) OR set 2
    let count = index.search_dnf(&[vec![0, 1], vec![2]], Order::Descending, &mut ids)?;
    assert_eq!(&ids[..count], &[300, 100]);
    Ok(())
}
```

The output slice sets the result limit. DNF results contain distinct IDs in the requested order. An empty outer slice matches no IDs. An empty clause or an out-of-range set ID yields `InvalidInput`.

The index directory is opened exclusively. Each nonempty set has its own file, created on first insertion. A single redo log commits a batch across all affected files, and opening the collection replays any pending batch. New indexes use four-byte slots after the first 30 prefix bits and support up to 8 GiB **per set file**. Use `Storage::create_wide` to create separate set files with eight-byte slots at every depth. Existing single-file indexes remain readable and writable in their original format and retain its size limits.

## Benchmark

On Linux, run `./reproduce.sh 2` with an available CPU number. The benchmark requires Rust, a C compiler, the RocksDB development headers and library, and Python 3. It compares the original BitmapTrie, bitmap-first traversal with per-set files and wide slots, and the same layout with narrow slots, alongside a RocksDB implementation that stores one key per posting. It measures synchronous insertions, file size, and warm top-16 two-set intersections. Results are written to `reproduced/`.
