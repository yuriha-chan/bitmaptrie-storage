//! Insert-only, file-backed collection of BitmapTrie sets.
//! Requires Unix and Rust 1.89 or later.
//!
//! Each set stores u64 keys and is selected by a u32 ID smaller than the
//! capacity specified at creation. A node link carries a byte offset into
//! the same data file. The occupancy bitmap selects a packed slot by rank
//! or a dense slot directly. Keys that share their first 60 bits can share
//! an inline 16-bit terminal mask.
//!
//! A successful insertion or batch is durable. One handle owns the directory
//! exclusively, and reads see its successful commits. A checksummed redo log
//! is published before modifying the data file and replayed on open if needed.
//! After a commit I/O error, drop the handle and reopen to determine which keys
//! are present. A promoted node's former extent stays in the file.
//!
//! # Example
//!
//! ```no_run
//! use bitmaptrie_storage::{Order, Storage};
//!
//! # fn main() -> std::io::Result<()> {
//! let mut sets = Storage::create("sets", 4)?;
//! sets.insert(0, 7)?;
//! sets.insert_batch([(0, 11), (1, 7), (1, 11)])?;
//! drop(sets);
//!
//! let sets = Storage::open("sets")?;
//! let mut common = [0; 2];
//! let count = sets.intersection(0, 1, Order::Descending, &mut common)?;
//! assert_eq!(&common[..count], &[11, 7]);
//! # Ok(())
//! # }
//! ```

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;

const MAGIC: &[u8; 8] = b"BTRIDX01";
const LOG_MAGIC: &[u8; 8] = b"BTRWAL01";
const HEADER: u64 = 16;
const PAYLOAD: u64 = (1 << 62) - 1;
const SMALL_CAPACITY: usize = 8;
const DENSE_CAPACITY: usize = 64;
const LOG_NAME: &str = "redo";
const TEMP_NAME: &str = "redo.tmp";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Link(u64);

impl Link {
    fn tag(self) -> u64 {
        self.0 >> 62
    }
    fn payload(self) -> u64 {
        self.0 & PAYLOAD
    }
    fn leaf(suffix: u64) -> Self {
        Self(suffix)
    }
    fn terminal(mask: u16) -> Self {
        Self((3 << 62) | u64::from(mask))
    }
    fn node(offset: u64, dense: bool) -> Self {
        Self((if dense { 2 } else { 1 }) << 62 | offset)
    }
    fn capacity(self) -> usize {
        if self.tag() == 2 {
            DENSE_CAPACITY
        } else {
            SMALL_CAPACITY
        }
    }
}

struct Node {
    bitmap: u64,
    links: [Link; DENSE_CAPACITY],
}

impl Node {
    fn empty() -> Self {
        Self {
            bitmap: 0,
            links: [Link(0); DENSE_CAPACITY],
        }
    }

    #[inline]
    fn slot(&self, branch: usize, dense: bool) -> usize {
        if dense {
            branch
        } else {
            (self.bitmap & ((1u64 << branch) - 1)).count_ones() as usize
        }
    }
}

#[derive(Clone, Copy)]
struct Word {
    bytes: [u8; 8],
    width: u8,
}

impl Word {
    fn full(value: u64) -> Self {
        Self {
            bytes: value.to_le_bytes(),
            width: 8,
        }
    }
    fn bytes(&self) -> &[u8] {
        &self.bytes[..usize::from(self.width)]
    }
}

struct Edit<'a> {
    storage: &'a Storage,
    writes: BTreeMap<u64, Word>,
    end: u64,
}

impl Edit<'_> {
    fn put(&mut self, at: u64, value: u64) {
        self.writes.insert(at, Word::full(value));
    }

    fn put_mask(&mut self, at: u64, mask: u16) {
        if let Some(word) = self.writes.get_mut(&at) {
            word.bytes[..2].copy_from_slice(&mask.to_le_bytes());
        } else {
            self.writes.insert(
                at,
                Word {
                    bytes: u64::from(mask).to_le_bytes(),
                    width: 2,
                },
            );
        }
    }

    fn allocate(&mut self, node: &Node, dense: bool) -> io::Result<Link> {
        let root = Link::node(self.end, dense);
        self.end = self
            .end
            .checked_add(8 * (root.capacity() as u64 + 1))
            .filter(|&end| end <= PAYLOAD)
            .ok_or_else(|| io::Error::other("index is full"))?;
        self.put(root.payload(), node.bitmap);
        for (slot, link) in node.links[..root.capacity()].iter().enumerate() {
            self.put(child_offset(root, slot), link.0);
        }
        Ok(root)
    }

    fn read_node(&self, link: Link) -> io::Result<Node> {
        self.storage.read_node(link, self.end, Some(&self.writes))
    }

    // Insert into a node, returning a new link only if the node moved.
    fn insert_node(&mut self, link: Link, depth: u32, key: u64) -> io::Result<Link> {
        let node = self.read_node(link)?;
        let shift = 58 - depth;
        let branch = ((key >> shift) & 63) as usize;
        let bit = 1u64 << branch;
        let suffix = key & ((1u64 << shift) - 1);
        let dense = link.tag() == 2;
        let slot = node.slot(branch, dense);
        if node.bitmap & bit != 0 {
            let child = node.links[slot];
            let at = child_offset(link, slot);
            if let Some(new_child) = self.insert_child(child, at, depth + 6, suffix)? {
                self.put(at, new_child.0);
            }
            return Ok(link);
        }
        let used = node.bitmap.count_ones() as usize;
        if !dense && used == SMALL_CAPACITY {
            let mut expanded = Node::empty();
            for (source, branch) in Bits(node.bitmap).enumerate() {
                expanded.links[branch] = node.links[source];
            }
            expanded.bitmap = node.bitmap | bit;
            expanded.links[branch] = Link::leaf(suffix);
            return self.allocate(&expanded, true);
        }
        if !dense {
            for index in (slot..used).rev() {
                self.put(child_offset(link, index + 1), node.links[index].0);
            }
        }
        self.put(child_offset(link, slot), Link::leaf(suffix).0);
        self.put(link.payload(), node.bitmap | bit);
        Ok(link)
    }

    fn insert_child(
        &mut self,
        link: Link,
        at: u64,
        depth: u32,
        suffix: u64,
    ) -> io::Result<Option<Link>> {
        validate_child(link, depth)?;
        match link.tag() {
            0 if link.payload() == suffix => Ok(None),
            0 if depth == 60 => Ok(Some(Link::terminal((1 << link.payload()) | (1 << suffix)))),
            0 => {
                // Build the shortest distinguishing path before publishing its link.
                let node = self.split_leaf(depth, link.payload(), suffix)?;
                Ok(Some(node))
            }
            3 => {
                let old = link.payload() as u16;
                let new = old | (1 << suffix);
                if new != old {
                    self.put_mask(at, new);
                }
                Ok(None)
            }
            _ => {
                let new = self.insert_node(link, depth, suffix)?;
                Ok((new != link).then_some(new))
            }
        }
    }

    fn split_leaf(&mut self, depth: u32, a: u64, b: u64) -> io::Result<Link> {
        let shift = 58 - depth;
        let a_branch = (a >> shift) as usize;
        let b_branch = (b >> shift) as usize;
        let suffix_mask = (1u64 << shift) - 1;
        let (a, b) = (a & suffix_mask, b & suffix_mask);
        let mut node = Node::empty();
        node.bitmap = (1 << a_branch) | (1 << b_branch);
        if a_branch != b_branch {
            let (first, second) = if a_branch < b_branch { (a, b) } else { (b, a) };
            node.links[0] = Link::leaf(first);
            node.links[1] = Link::leaf(second);
        } else if depth + 6 == 60 {
            node.links[0] = Link::terminal((1 << a) | (1 << b));
        } else {
            node.links[0] = self.split_leaf(depth + 6, a, b)?;
        }
        self.allocate(&node, false)
    }

    fn add(&mut self, set: u32, key: u64) -> io::Result<()> {
        let at = self.storage.root_offset(set)?;
        let old = match self.writes.get(&at) {
            Some(word) => Link(u64::from_le_bytes(word.bytes)),
            None => self.storage.read_root(set)?,
        };
        let new = if old.0 == 0 {
            let mut node = Node::empty();
            node.bitmap = 1 << (key >> 58);
            node.links[0] = Link::leaf(key & ((1 << 58) - 1));
            self.allocate(&node, false)?
        } else {
            self.insert_node(old, 0, key)?
        };
        if new != old {
            self.put(at, new.0);
        }
        Ok(())
    }
}

fn child_offset(link: Link, slot: usize) -> u64 {
    link.payload() + 8 * (slot as u64 + 1)
}

fn validate_child(link: Link, depth: u32) -> io::Result<()> {
    let valid = match link.tag() {
        0 => link.payload() < (1u64 << (64 - depth)),
        3 => depth == 60 && (1..=u64::from(u16::MAX)).contains(&link.payload()),
        _ => depth < 60,
    };
    if valid {
        Ok(())
    } else {
        Err(invalid("invalid child link"))
    }
}

struct Bits(u64);
impl Iterator for Bits {
    type Item = usize;
    fn next(&mut self) -> Option<Self::Item> {
        if self.0 == 0 {
            return None;
        }
        let branch = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(branch)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    Ascending,
    Descending,
}

impl Order {
    fn take(self, bits: &mut u64) -> usize {
        let branch = match self {
            Self::Ascending => bits.trailing_zeros() as usize,
            Self::Descending => 63 - bits.leading_zeros() as usize,
        };
        *bits &= !(1u64 << branch);
        branch
    }
}

/// A local, exclusively opened collection of sets. Set IDs are integers in 0..set_capacity.
pub struct Storage {
    data: File,
    directory: File,
    path: std::path::PathBuf,
    _lock: File,
    sets: u32,
    start: u64,
    end: u64,
    poisoned: bool,
}

impl Storage {
    /// Creates an index in a new directory. The parent directory must exist.
    pub fn create(path: impl AsRef<Path>, set_capacity: u32) -> io::Result<Self> {
        if set_capacity == 0 {
            return Err(bad_input("set_capacity must be positive"));
        }
        let path = path.as_ref();
        fs::create_dir(path)?;
        let directory = File::open(path)?;
        let lock = Self::lock(path)?;
        let data = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path.join("index"))?;
        let start = HEADER + 8 * u64::from(set_capacity);
        let mut header = [0; HEADER as usize];
        header[..8].copy_from_slice(MAGIC);
        header[8..12].copy_from_slice(&set_capacity.to_le_bytes());
        data.set_len(start)?;
        data.write_all_at(&header, 0)?;
        data.sync_all()?;
        directory.sync_all()?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        File::open(parent)?.sync_all()?;
        Ok(Self {
            data,
            directory,
            path: path.to_path_buf(),
            _lock: lock,
            sets: set_capacity,
            start,
            end: start,
            poisoned: false,
        })
    }

    /// Opens an existing index and replays a committed log if present.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref();
        let directory = File::open(path)?;
        let lock = Self::lock(path)?;
        let data = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path.join("index"))?;
        let mut header = [0; HEADER as usize];
        data.read_exact_at(&mut header, 0)?;
        let sets = u32::from_le_bytes(header[8..12].try_into().unwrap());
        if &header[..8] != MAGIC || sets == 0 || header[12..] != [0; 4] {
            return Err(invalid("invalid index header"));
        }
        let start = HEADER + 8 * u64::from(sets);
        let end = data.metadata()?.len();
        if end < start || end > PAYLOAD || end % 8 != 0 {
            return Err(invalid("invalid index length"));
        }
        let mut storage = Self {
            data,
            directory,
            path: path.to_path_buf(),
            _lock: lock,
            sets,
            start,
            end,
            poisoned: false,
        };
        storage.recover()?;
        Ok(storage)
    }

    fn lock(path: &Path) -> io::Result<File> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path.join("lock"))?;
        file.try_lock().map_err(io::Error::from)?;
        Ok(file)
    }

    fn ready(&self) -> io::Result<()> {
        if self.poisoned {
            Err(io::Error::other("commit failed; reopen this index"))
        } else {
            Ok(())
        }
    }

    fn root_offset(&self, set: u32) -> io::Result<u64> {
        if set >= self.sets {
            return Err(bad_input("set ID is outside the root directory"));
        }
        Ok(HEADER + 8 * u64::from(set))
    }

    fn read_root(&self, set: u32) -> io::Result<Link> {
        let mut bytes = [0; 8];
        self.data
            .read_exact_at(&mut bytes, self.root_offset(set)?)?;
        let link = Link(u64::from_le_bytes(bytes));
        if link.0 == 0 || matches!(link.tag(), 1 | 2) {
            Ok(link)
        } else {
            Err(invalid("invalid root link"))
        }
    }

    fn read_node(
        &self,
        link: Link,
        end: u64,
        overlay: Option<&BTreeMap<u64, Word>>,
    ) -> io::Result<Node> {
        let start = link.payload();
        let bytes = (link.capacity() + 1) * 8;
        let stop = start + bytes as u64;
        if !matches!(link.tag(), 1 | 2) || start < self.start || start % 8 != 0 || stop > end {
            return Err(invalid("node offset is outside the index"));
        }
        let mut buf = [0; (DENSE_CAPACITY + 1) * 8];
        let existing = self.end.saturating_sub(start).min(bytes as u64) as usize;
        if existing != 0 {
            self.data.read_exact_at(&mut buf[..existing], start)?;
        }
        if let Some(overlay) = overlay {
            for (&at, word) in overlay.range(start..stop) {
                let local = (at - start) as usize;
                buf[local..local + usize::from(word.width)].copy_from_slice(word.bytes());
            }
        }
        let bitmap = u64::from_le_bytes(buf[..8].try_into().unwrap());
        if bitmap == 0 || (link.tag() == 1 && bitmap.count_ones() as usize > SMALL_CAPACITY) {
            return Err(invalid("invalid node bitmap"));
        }
        let mut node = Node::empty();
        node.bitmap = bitmap;
        for (slot, bytes) in buf[8..bytes].chunks_exact(8).enumerate() {
            node.links[slot] = Link(u64::from_le_bytes(bytes.try_into().unwrap()));
        }
        Ok(node)
    }

    /// Inserts one key into a set.
    pub fn insert(&mut self, set: u32, key: u64) -> io::Result<()> {
        self.insert_batch([(set, key)])
    }

    /// Atomically inserts (set ID, key) pairs. Duplicate pairs are idempotent.
    pub fn insert_batch(
        &mut self,
        entries: impl IntoIterator<Item = (u32, u64)>,
    ) -> io::Result<()> {
        self.ready()?;
        let mut edit = Edit {
            storage: self,
            writes: BTreeMap::new(),
            end: self.end,
        };
        for (set, key) in entries {
            edit.add(set, key)?;
        }
        let (end, writes) = (edit.end, edit.writes);
        if writes.is_empty() {
            return Ok(());
        }
        self.poisoned = true;
        self.publish(end, &writes)?;
        self.apply(end, &writes)?;
        self.clear_log()?;
        self.poisoned = false;
        Ok(())
    }

    pub fn contains(&self, set: u32, key: u64) -> io::Result<bool> {
        self.ready()?;
        let link = self.read_root(set)?;
        if link.0 == 0 {
            return Ok(false);
        }
        self.contains_node(link, 0, key)
    }

    fn contains_node(&self, link: Link, depth: u32, key: u64) -> io::Result<bool> {
        let node = self.read_node(link, self.end, None)?;
        let shift = 58 - depth;
        let branch = ((key >> shift) & 63) as usize;
        if node.bitmap & (1 << branch) == 0 {
            return Ok(false);
        }
        let child = node.links[node.slot(branch, link.tag() == 2)];
        self.contains_child(child, depth + 6, key & ((1 << shift) - 1))
    }

    fn contains_child(&self, link: Link, depth: u32, suffix: u64) -> io::Result<bool> {
        validate_child(link, depth)?;
        match link.tag() {
            0 => Ok(link.payload() == suffix),
            3 => Ok(link.payload() & (1 << suffix) != 0),
            _ => self.contains_node(link, depth, suffix),
        }
    }

    /// Writes up to output.len() common IDs in order and returns the number written.
    pub fn intersection(
        &self,
        a: u32,
        b: u32,
        order: Order,
        output: &mut [u64],
    ) -> io::Result<usize> {
        self.ready()?;
        let a = self.read_root(a)?;
        let b = self.read_root(b)?;
        if a.0 == 0 || b.0 == 0 || output.is_empty() {
            return Ok(0);
        }
        let mut query = Query {
            storage: self,
            order,
            output,
            count: 0,
        };
        query.nodes(a, b, 0, 0)?;
        Ok(query.count)
    }

    fn publish(&self, end: u64, writes: &BTreeMap<u64, Word>) -> io::Result<()> {
        let path = self.path.join(TEMP_NAME);
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        let mut bytes = Vec::with_capacity(24 + writes.len() * 17);
        bytes.extend_from_slice(LOG_MAGIC);
        bytes.extend_from_slice(&end.to_le_bytes());
        for (&offset, word) in writes {
            bytes.extend_from_slice(&offset.to_le_bytes());
            bytes.push(word.width);
            bytes.extend_from_slice(word.bytes());
        }
        bytes.extend_from_slice(&checksum(&bytes).to_le_bytes());
        file.write_all(&bytes)?;
        file.sync_all()?;
        fs::rename(path, self.path.join(LOG_NAME))?;
        self.directory.sync_all()
    }

    fn apply(&mut self, end: u64, writes: &BTreeMap<u64, Word>) -> io::Result<()> {
        if end != self.end {
            self.data.set_len(end)?;
        }
        let mut start = 0;
        let mut run = Vec::new();
        for (&offset, word) in writes {
            if start + run.len() as u64 != offset || run.len() >= 64 * 1024 {
                if !run.is_empty() {
                    self.data.write_all_at(&run, start)?;
                }
                run.clear();
                start = offset;
            }
            run.extend_from_slice(word.bytes());
        }
        if !run.is_empty() {
            self.data.write_all_at(&run, start)?;
        }
        self.data.sync_data()?;
        self.end = end;
        Ok(())
    }

    fn clear_log(&self) -> io::Result<()> {
        fs::remove_file(self.path.join(LOG_NAME))?;
        self.directory.sync_all()
    }

    fn recover(&mut self) -> io::Result<()> {
        match fs::remove_file(self.path.join(TEMP_NAME)) {
            Ok(()) => self.directory.sync_all()?,
            Err(err) if err.kind() == io::ErrorKind::NotFound => (),
            Err(err) => return Err(err),
        }
        let mut file = match File::open(self.path.join(LOG_NAME)) {
            Ok(file) => file,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(err) => return Err(err),
        };
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        let (end, writes) = decode_log(&bytes, self.start, self.end)?;
        self.apply(end, &writes)?;
        self.clear_log()
    }
}

struct Query<'a> {
    storage: &'a Storage,
    order: Order,
    output: &'a mut [u64],
    count: usize,
}

impl Query<'_> {
    fn emit(&mut self, key: u64) {
        self.output[self.count] = key;
        self.count += 1;
    }

    fn nodes(&mut self, a: Link, b: Link, depth: u32, prefix: u64) -> io::Result<()> {
        let first = self.storage.read_node(a, self.storage.end, None)?;
        let second;
        let other = if a == b {
            &first
        } else {
            second = self.storage.read_node(b, self.storage.end, None)?;
            &second
        };
        let mut shared = first.bitmap & other.bitmap;
        while shared != 0 && self.count < self.output.len() {
            let branch = self.order.take(&mut shared);
            let prefix = prefix | ((branch as u64) << (58 - depth));
            let a_child = first.links[first.slot(branch, a.tag() == 2)];
            let b_child = other.links[other.slot(branch, b.tag() == 2)];
            let depth = depth + 6;
            validate_child(a_child, depth)?;
            validate_child(b_child, depth)?;
            match (a_child.tag(), b_child.tag()) {
                (0, _) => {
                    if self
                        .storage
                        .contains_child(b_child, depth, a_child.payload())?
                    {
                        self.emit(prefix | a_child.payload());
                    }
                }
                (_, 0) => {
                    if self
                        .storage
                        .contains_child(a_child, depth, b_child.payload())?
                    {
                        self.emit(prefix | b_child.payload());
                    }
                }
                (3, 3) => {
                    let mut mask = a_child.payload() & b_child.payload();
                    while mask != 0 && self.count < self.output.len() {
                        self.emit(prefix | self.order.take(&mut mask) as u64);
                    }
                }
                _ => self.nodes(a_child, b_child, depth, prefix)?,
            }
        }
        Ok(())
    }
}

fn decode_log(
    bytes: &[u8],
    start: u64,
    current_end: u64,
) -> io::Result<(u64, BTreeMap<u64, Word>)> {
    if bytes.len() < 28 || &bytes[..8] != LOG_MAGIC {
        return Err(invalid("invalid redo header"));
    }
    let (payload, trailer) = bytes.split_at(bytes.len() - 4);
    if checksum(payload) != u32::from_le_bytes(trailer.try_into().unwrap()) {
        return Err(invalid("redo checksum mismatch"));
    }
    let end = u64::from_le_bytes(payload[8..16].try_into().unwrap());
    if end < current_end || end > PAYLOAD || end % 8 != 0 {
        return Err(invalid("invalid redo file length"));
    }
    let mut entries = &payload[16..];
    let mut writes = BTreeMap::new();
    let mut previous = 0;
    while !entries.is_empty() {
        if entries.len() < 9 {
            return Err(invalid("truncated redo entry"));
        }
        let offset = u64::from_le_bytes(entries[..8].try_into().unwrap());
        let width = entries[8];
        let size = usize::from(width);
        if !matches!(width, 2 | 8)
            || (width == 2 && offset < start)
            || offset < HEADER
            || offset <= previous
            || offset % 8 != 0
            || offset >= end
            || entries.len() < 9 + size
        {
            return Err(invalid("invalid redo entry"));
        }
        let mut word = Word {
            bytes: [0; 8],
            width,
        };
        word.bytes[..size].copy_from_slice(&entries[9..9 + size]);
        writes.insert(offset, word);
        previous = offset;
        entries = &entries[9 + size..];
    }
    if writes.is_empty() {
        return Err(invalid("empty redo record"));
    }
    Ok((end, writes))
}

fn checksum(bytes: &[u8]) -> u32 {
    let mut state = !0u32;
    for &byte in bytes {
        state ^= u32::from(byte);
        for _ in 0..8 {
            state = (state >> 1) ^ (0xedb8_8320 & 0u32.wrapping_sub(state & 1));
        }
    }
    !state
}

fn bad_input(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TestDir(std::path::PathBuf);
    impl TestDir {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            Self(std::env::temp_dir().join(format!(
                "bitmaptrie-storage-{}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos(),
                NEXT.fetch_add(1, Ordering::Relaxed),
            )))
        }
    }
    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn existing_terminal_changes_only_two_bytes_and_duplicate_writes_nothing() -> io::Result<()> {
        let dir = TestDir::new();
        let mut index = Storage::create(&dir.0, 2)?;
        let first = u64::MAX - 15;
        index.insert_batch([(0, first), (0, first + 1)])?;
        let before = fs::read(dir.0.join("index"))?;
        let mut edit = Edit {
            storage: &index,
            writes: BTreeMap::new(),
            end: index.end,
        };
        edit.add(0, first + 9)?;
        assert_eq!(edit.end, index.end);
        assert_eq!(edit.writes.len(), 1);
        let (&at, word) = edit.writes.first_key_value().unwrap();
        assert_eq!(word.width, 2);
        index.insert(0, first + 9)?;
        let after = fs::read(dir.0.join("index"))?;
        assert_eq!(before.len(), after.len());
        assert_eq!(&before[..at as usize], &after[..at as usize]);
        assert_eq!(&before[at as usize + 2..], &after[at as usize + 2..]);
        assert!(index.contains(0, first + 9)?);
        let mut edit = Edit {
            storage: &index,
            writes: BTreeMap::new(),
            end: index.end,
        };
        edit.add(0, first + 9)?;
        assert!(edit.writes.is_empty());
        Ok(())
    }

    #[test]
    fn promotion_keeps_existing_links_and_root_directly_addressable() -> io::Result<()> {
        let dir = TestDir::new();
        let mut index = Storage::create(&dir.0, 2)?;
        let branches = [63, 37, 4, 12, 0, 35, 7, 19, 3];
        let keys = branches.map(|branch| (branch << 58) | 3);
        let pairs = |key| [(0, key), (1, key)];
        index.insert_batch(keys[..8].iter().copied().flat_map(pairs))?;
        let old = index.read_root(0)?;
        assert_eq!(old.tag(), 1);
        index.insert_batch(pairs(keys[8]))?;
        let root = index.read_root(0)?;
        assert_eq!(root.tag(), 2);
        assert!(root.payload() > old.payload());
        drop(index);
        let index = Storage::open(&dir.0)?;
        assert_eq!(index.read_root(0)?, root);
        for key in keys {
            assert!(index.contains(0, key)?);
            assert!(!index.contains(0, key + 1)?);
        }
        Ok(())
    }

    #[test]
    fn compact_node_shifts_links_containing_staged_mask_changes() -> io::Result<()> {
        let dir = TestDir::new();
        let mut index = Storage::create(&dir.0, 2)?;
        index.insert_batch([(0, 32), (0, 33)])?;
        let end = index.end;
        index.insert_batch([(0, 39), (0, 0), (0, 38)])?;
        assert_eq!(index.end, end);
        for key in [0, 32, 33, 38, 39] {
            assert!(index.contains(0, key)?);
        }
        for key in [1, 31, 34, 40] {
            assert!(!index.contains(0, key)?);
        }
        Ok(())
    }

    #[test]
    fn redo_recovers_partially_applied_batch_and_ignores_unpublished_log() -> io::Result<()> {
        let dir = TestDir::new();
        let mut index = Storage::create(&dir.0, 3)?;
        index.insert_batch([(0, 0), (1, 0), (0, 1), (1, 1)])?;
        let mut edit = Edit {
            storage: &index,
            writes: BTreeMap::new(),
            end: index.end,
        };
        edit.add(0, 2)?;
        edit.add(1, 2)?;
        edit.add(2, u64::MAX)?;
        let (end, writes) = (edit.end, edit.writes);
        index.publish(end, &writes)?;
        // Simulate failure after extending the file and writing only one field.
        index.data.set_len(end)?;
        let (&offset, word) = writes.first_key_value().unwrap();
        index.data.write_all_at(word.bytes(), offset)?;
        index.data.sync_data()?;
        drop(index);
        let index = Storage::open(&dir.0)?;
        let mut out = [0; 16];
        let count = index.intersection(0, 1, Order::Ascending, &mut out)?;
        assert_eq!(&out[..count], &[0, 1, 2]);
        assert!(index.contains(2, u64::MAX)?);
        assert!(!dir.0.join(LOG_NAME).exists());
        assert!(Storage::open(&dir.0).is_err());
        fs::write(dir.0.join(TEMP_NAME), b"incomplete")?;
        drop(index);
        let index = Storage::open(&dir.0)?;
        assert!(!dir.0.join(TEMP_NAME).exists());
        assert!(index.contains(2, u64::MAX)?);
        Ok(())
    }

    #[test]
    fn bad_batch_does_not_change_the_index() -> io::Result<()> {
        let dir = TestDir::new();
        let mut index = Storage::create(&dir.0, 2)?;
        assert!(index.insert_batch([(0, 0), (1, 0), (2, 1)]).is_err());
        assert!(!index.contains(0, 0)?);
        assert!(!index.contains(1, 0)?);
        assert_eq!(index.end, index.start);
        Ok(())
    }

    #[test]
    fn corrupt_redo_is_rejected() -> io::Result<()> {
        let dir = TestDir::new();
        let index = Storage::create(&dir.0, 1)?;
        let mut edit = Edit {
            storage: &index,
            writes: BTreeMap::new(),
            end: index.end,
        };
        edit.add(0, 42)?;
        index.publish(edit.end, &edit.writes)?;
        let log = OpenOptions::new().write(true).open(dir.0.join(LOG_NAME))?;
        log.write_all_at(&[0x40], 8)?;
        drop(index);
        let error = Storage::open(&dir.0)
            .err()
            .expect("corrupt redo should fail");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        Ok(())
    }

    #[test]
    fn ordered_limited_and_agrees_with_sets_after_reopen() -> io::Result<()> {
        let dir = TestDir::new();
        let mut index = Storage::create(&dir.0, 4)?;
        let mut expected: [BTreeSet<u64>; 4] = std::array::from_fn(|_| BTreeSet::new());
        let mut rng = 1281u64;
        let mut events = Vec::new();
        let sets = [vec![0, 1], vec![0], vec![1, 2], vec![0, 2], vec![1, 1]];
        for i in 0..2500 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let key = match i % 4 {
                0 => rng,
                1 => rng & 255,
                2 => u64::MAX - (rng & 1023),
                _ => (1u64 << 51) | (rng & 4095),
            };
            let these = &sets[i % sets.len()];
            for &set in these {
                expected[set as usize].insert(key);
            }
            events.push((key, these.as_slice()));
        }
        for batch in events.chunks(97) {
            index.insert_batch(
                batch
                    .iter()
                    .flat_map(|&(key, sets)| sets.iter().map(move |&set| (set, key))),
            )?;
        }
        drop(index);
        let index = Storage::open(&dir.0)?;
        for a in 0..4 {
            for &(key, _) in &events {
                assert_eq!(index.contains(a, key)?, expected[a as usize].contains(&key));
            }
            for b in 0..4 {
                let reference: Vec<_> = expected[a as usize]
                    .intersection(&expected[b as usize])
                    .copied()
                    .collect();
                for order in [Order::Ascending, Order::Descending] {
                    let mut out = [0; 16];
                    let n = index.intersection(a, b, order, &mut out)?;
                    let keys: Vec<_> = if order == Order::Ascending {
                        reference.iter().copied().take(16).collect()
                    } else {
                        reference.iter().rev().copied().take(16).collect()
                    };
                    assert_eq!(&out[..n], keys);
                }
            }
        }
        Ok(())
    }
}
