#![allow(dead_code)]

mod clock;
mod storage;
mod workload;

use clock::Timeline;
use std::ffi::{c_char, c_void, CString};
use std::fs;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::time::Instant;
use storage::{Order, Storage};
use workload::*;

const RANK_LIMIT: u32 = 1 << 21;
const BATCH: usize = 256;
const SINGLE: usize = 128;
const LIMIT: usize = 16;
const QUERY_REPEATS: usize = 8;
const LAYOUTS_USED: [&str; 2] = ["poisson_daily", "poisson_pulse"];
const TRENDS_USED: [&str; 2] = ["iid", "block32"];
const LEVEL: &str = "pos050";

#[repr(C)]
#[derive(Clone, Copy)]
struct Posting { term: u32, key: u64 }

unsafe extern "C" {
    fn rock_open(path: *const c_char) -> *mut c_void;
    fn rock_close(backend: *mut c_void);
    fn rock_insert(backend: *mut c_void, args: *const Posting, len: usize);
    fn rock_search(backend: *mut c_void, a: u32, b: u32, out: *mut u64, cap: usize) -> usize;
    fn rock_flush(backend: *mut c_void);
    fn rock_compact(backend: *mut c_void);
}

struct Rock(*mut c_void);

impl Rock {
    fn open(path: &Path) -> Self {
        let path = CString::new(path.as_os_str().as_bytes()).unwrap();
        let handle = unsafe { rock_open(path.as_ptr()) };
        assert!(!handle.is_null());
        Self(handle)
    }
}

impl Drop for Rock {
    fn drop(&mut self) { unsafe { rock_close(self.0) }; }
}

enum Backend { Trie(Storage), Rock(Rock) }

impl Backend {
    fn init(name: &str, path: &Path) -> io::Result<Self> {
        Ok(if name == "bitmaptrie" {
            Self::Trie(if std::env::var_os("BITMAPTRIE_WIDE").is_some() {
                Storage::create_wide(path, TERMS as u32)?
            } else {
                Storage::create(path, TERMS as u32)?
            })
        } else {
            Self::Rock(Rock::open(path))
        })
    }

    fn reopen(name: &str, path: &Path) -> io::Result<Self> {
        Ok(if name == "bitmaptrie" {
            Self::Trie(Storage::open(path)?)
        } else {
            Self::Rock(Rock::open(path))
        })
    }

    fn insert(&mut self, rows: &[Posting]) -> io::Result<()> {
        match self {
            Self::Trie(trie) => trie.insert_batch(rows.iter().map(|row| (row.term, row.key))),
            Self::Rock(rock) => {
                unsafe { rock_insert(rock.0, rows.as_ptr(), rows.len()) };
                Ok(())
            }
        }
    }

    fn search(&self, a: u32, b: u32, out: &mut [u64; LIMIT]) -> io::Result<usize> {
        match self {
            Self::Trie(trie) => trie.intersection(a, b, Order::Descending, out),
            Self::Rock(rock) => Ok(unsafe { rock_search(rock.0, a, b, out.as_mut_ptr(), out.len()) }),
        }
    }

    fn flush(&self) {
        if let Self::Rock(rock) = self { unsafe { rock_flush(rock.0) }; }
    }

    fn compact(&self) {
        if let Self::Rock(rock) = self { unsafe { rock_compact(rock.0) }; }
    }
}

fn size(path: &Path) -> io::Result<(u64, u64, u64)> {
    let (mut logical, mut allocated, mut sst) = (0, 0, 0);
    for file in fs::read_dir(path)? {
        let file = file?;
        let metadata = file.metadata()?;
        if metadata.is_dir() {
            let (l, a, s) = size(&file.path())?;
            logical += l;
            allocated += a;
            sst += s;
        } else if metadata.is_file() {
            logical += metadata.len();
            allocated += metadata.blocks() * 512;
            if file.path().extension().is_some_and(|ext| ext == "sst") {
                sst += metadata.len();
            }
        }
    }
    Ok((logical, allocated, sst))
}

struct Query {
    a: u32,
    b: u32,
    full_matches: usize,
    expected: Vec<u64>,
}

fn writes(
    name: &str,
    case: &str,
    path: &Path,
    docs: &[(u64, u64)],
    queries: &[Query],
) -> io::Result<()> {
    let mut backend = Backend::init(name, path)?;
    let split = docs.len().checked_sub(SINGLE).unwrap();
    let mut rows = Vec::new();
    for (mode, slice, batch_size) in [
        ("batch256", &docs[..split], BATCH),
        ("single", &docs[split..], 1),
    ] {
        for batch in slice.chunks(batch_size) {
            rows.clear();
            for &(key, mask) in batch {
                for term in positions(mask) {
                    rows.push(Posting { term: term as u32, key });
                }
            }
            let start = Instant::now();
            backend.insert(std::hint::black_box(&rows))?;
            let time = start.elapsed().as_nanos();
            println!("write,{case},{name},{mode},{},{},{time}", batch.len(), rows.len());
        }
    }

    let snapshot = |stage: &str| -> io::Result<()> {
        let (bytes, allocated, sst) = size(path)?;
        println!("size,{case},{name},{stage},{bytes},{allocated},{sst}");
        Ok(())
    };
    snapshot("after_writes")?;
    backend.flush();
    snapshot("flushed")?;
    backend.compact();
    drop(backend);
    snapshot("compacted")?;

    let backend = Backend::reopen(name, path)?;
    let mut out = [0; LIMIT];
    for query in queries {
        let len = backend.search(query.a, query.b, &mut out)?;
        assert_eq!(&out[..len], &query.expected, "{name} {case} query {} {}", query.a, query.b);
    }
    for _ in 0..QUERY_REPEATS {
        for query in queries {
            let start = Instant::now();
            let n = backend.search(query.a, query.b, &mut out)?;
            std::hint::black_box(&out[..n]);
            let time = start.elapsed().as_nanos();
            assert_eq!(n, query.expected.len());
            println!("query,{case},{name},warm,{},{},{time}", query.full_matches, n);
        }
    }
    drop(backend);
    fs::remove_dir_all(path)?;
    Ok(())
}

fn main() -> io::Result<()> {
    let dir = std::env::args_os().nth(1).expect("usage: bench WORKDIR [SEED]");
    let seed_filter = std::env::args().nth(2).map(|value| value.parse::<u64>().unwrap());
    let dir = Path::new(&dir);
    assert!(dir.is_dir());
    let pairs = pairs();
    println!("kind,layout,denom,temporal,seed,backend,stage,n1,n2,n3");
    for seed in [101, 202, 303] {
        if seed_filter.is_some_and(|value| value != seed) { continue; }
        let timelines = LAYOUTS_USED.map(|layout| Timeline::new(layout, seed));
        for denom in DENOMINATORS {
            for trend in TRENDS_USED {
                let mut corpus = generate(trend, denom, LEVEL, seed);
                let end = corpus.partition_point(|&(rank, _)| rank < RANK_LIMIT);
                corpus.truncate(end);
                let answers = reference(&corpus, &pairs);
                for (layout, timeline) in LAYOUTS_USED.into_iter().zip(&timelines) {
                    let case = format!("{layout},{denom},{trend},{seed}");
                    let docs: Vec<_> = corpus.iter().map(|&(rank, mask)| (timeline.id(rank), mask)).collect();
                    let queries: Vec<_> = pairs.iter().zip(&answers).flat_map(|(group, answers)| {
                        group.iter().zip(answers).map(|(&(a, b), ids)| Query {
                            a: a as u32,
                            b: b as u32,
                            full_matches: ids.len(),
                            expected: ids.iter().rev().take(LIMIT).map(|&rank| timeline.id(rank)).collect(),
                        })
                    }).collect();
                    let names = if (seed + denom as u64 + u64::from(trend == "iid") + u64::from(layout == "poisson_pulse")) % 2 == 0 {
                        ["bitmaptrie", "rocksdb"]
                    } else {
                        ["rocksdb", "bitmaptrie"]
                    };
                    for backend in names {
                        let target = dir.join(backend);
                        assert!(!target.exists());
                        writes(backend, &case, &target, &docs, &queries)?;
                    }
                }
            }
        }
    }
    Ok(())
}
