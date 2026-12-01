//! Insert-only, file-backed collection of BitmapTrie sets.
//! Requires Unix and Rust 1.89 or later.
//!
//! Each set stores u64 keys and is selected by a u32 ID smaller than the
//! capacity specified at creation. A node link carries a byte offset into
//! the same data file. The occupancy bitmap selects a packed slot by rank
//! or a dense slot directly. Keys that share their first 60 bits can share
//! an inline 16-bit terminal mask. New indexes use 32-bit slots after the
//! first 30 prefix bits. Each nonempty set has its own file of up to 8 GiB.
//! The original single-file formats can still be opened. Wide collections
//! created explicitly also use separate files for their sets.
//!
//! A successful insertion or batch is durable. One handle owns the directory
//! exclusively, and reads see its successful commits. A checksummed redo log
//! is published before modifying the affected set files and replayed on open if needed.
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
use std::io::{self, Write};
use std::ffi::{c_int, c_long, c_void};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};
use std::path::Path;

const MAGIC: &[u8; 8] = b"BTRIDX01";
const NARROW_MAGIC: &[u8; 8] = b"BTRIDX02";
const SHARDED_MAGIC: &[u8; 8] = b"BTRSET03";
const BATCH_MAGIC: &[u8; 8] = b"BTRWAL03";
const SET_START: u64 = HEADER + 8;
const CACHE_CAPACITY: usize = 128;
const NARROW_LIMIT: u64 = 1 << 33;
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

fn decode_link(bytes: &[u8]) -> Link {
    if bytes.len() == 4 {
        let raw = u64::from(u32::from_le_bytes(bytes.try_into().unwrap()));
        let tag = raw >> 30;
        let payload = raw & ((1 << 30) - 1);
        Link((tag << 62) | if matches!(tag, 1 | 2) { payload << 3 } else { payload })
    } else {
        Link(u64::from_le_bytes(bytes.try_into().unwrap()))
    }
}

fn decode_root(bytes: &[u8]) -> io::Result<Link> {
    let link = decode_link(bytes);
    if link.0 == 0 || matches!(link.tag(), 1 | 2) {
        Ok(link)
    } else {
        Err(invalid("invalid root link"))
    }
}

fn encode_narrow(link: Link) -> u32 {
    let payload = if matches!(link.tag(), 1 | 2) {
        link.payload() >> 3
    } else {
        link.payload()
    };
    assert!(payload < (1 << 30));
    ((link.tag() << 30) | payload) as u32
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
    storage: &'a IndexFile,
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

    fn put_link(&mut self, at: u64, link: Link, width: u64) {
        if width == 4 {
            let mut word = Word::full(u64::from(encode_narrow(link)));
            word.width = 4;
            self.writes.insert(at, word);
        } else {
            self.put(at, link.0);
        }
    }

    fn allocate(&mut self, node: &Node, dense: bool, depth: u32) -> io::Result<Link> {
        let root = Link::node(self.end, dense);
        let width = self.storage.slot_width(depth);
        self.end = self
            .end
            .checked_add(8 + width * root.capacity() as u64)
            .filter(|&end| end <= self.storage.file_limit())
            .ok_or_else(|| io::Error::other("index is full"))?;
        self.put(root.payload(), node.bitmap);
        for (slot, link) in node.links[..root.capacity()].iter().enumerate() {
            self.put_link(child_offset(root, slot, width), *link, width);
        }
        Ok(root)
    }

    fn read_node(&self, link: Link, depth: u32) -> io::Result<Node> {
        self.storage.read_node(link, depth, self.end, Some(&self.writes))
    }

    // Insert into a node, returning a new link only if the node moved.
    fn insert_node(&mut self, link: Link, depth: u32, key: u64) -> io::Result<Link> {
        let node = self.read_node(link, depth)?;
        let width = self.storage.slot_width(depth);
        let shift = 58 - depth;
        let branch = ((key >> shift) & 63) as usize;
        let bit = 1u64 << branch;
        let suffix = key & ((1u64 << shift) - 1);
        let dense = link.tag() == 2;
        let slot = node.slot(branch, dense);
        if node.bitmap & bit != 0 {
            let child = node.links[slot];
            let at = child_offset(link, slot, width);
            if let Some(new_child) = self.insert_child(child, at, depth + 6, suffix)? {
                self.put_link(at, new_child, width);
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
            return self.allocate(&expanded, true, depth);
        }
        if !dense {
            for index in (slot..used).rev() {
                self.put_link(child_offset(link, index + 1, width), node.links[index], width);
            }
        }
        self.put_link(child_offset(link, slot, width), Link::leaf(suffix), width);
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
        self.allocate(&node, false, depth)
    }

    fn add(&mut self, at: u64, key: u64) -> io::Result<()> {
        let old = match self.writes.get(&at) {
            Some(word) => Link(u64::from_le_bytes(word.bytes)),
            None => self.storage.read_root(at)?,
        };
        let new = if old.0 == 0 {
            let mut node = Node::empty();
            node.bitmap = 1 << (key >> 58);
            node.links[0] = Link::leaf(key & ((1 << 58) - 1));
            self.allocate(&node, false, 0)?
        } else {
            self.insert_node(old, 0, key)?
        };
        if new != old {
            self.put(at, new.0);
        }
        Ok(())
    }
}

fn child_offset(link: Link, slot: usize, width: u64) -> u64 {
    link.payload() + 8 + width * slot as u64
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
    directory: File,
    path: std::path::PathBuf,
    _lock: File,
    sets: u32,
    narrow: bool,
    poisoned: bool,
    legacy: Option<Arc<IndexFile>>,
    cache: Mutex<BTreeMap<u32, Arc<IndexFile>>>,
}

struct IndexFile {
    data: Option<File>,
    start: u64,
    end: u64,
    narrow: bool,
    mapping: OnceLock<Mapping>,
}

type Writes = BTreeMap<u64, Word>;
type Batch = BTreeMap<u32, (u64, Writes)>;

impl Storage {
    /// Creates a collection with a separate file for each nonempty set.
    pub fn create(path: impl AsRef<Path>, set_capacity: u32) -> io::Result<Self> {
        Self::create_with_slots(path.as_ref(), set_capacity, true, false)
    }

    /// Creates a collection using eight-byte slots at every depth.
    pub fn create_wide(path: impl AsRef<Path>, set_capacity: u32) -> io::Result<Self> {
        Self::create_with_slots(path.as_ref(), set_capacity, false, false)
    }

    fn create_with_slots(path: &Path, sets: u32, narrow: bool, legacy: bool) -> io::Result<Self> {
        if sets == 0 {
            return Err(bad_input("set_capacity must be positive"));
        }
        fs::create_dir(path)?;
        let directory = File::open(path)?;
        let lock = Self::lock(path)?;
        let data = OpenOptions::new().read(true).write(true).create_new(true)
            .open(path.join("index"))?;
        let mut header = [0; HEADER as usize];
        let magic = if legacy {
            if narrow { NARROW_MAGIC } else { MAGIC }
        } else {
            header[12] = u8::from(narrow);
            SHARDED_MAGIC
        };
        header[..8].copy_from_slice(magic);
        header[8..12].copy_from_slice(&sets.to_le_bytes());
        if legacy {
            data.set_len(HEADER + 8 * u64::from(sets))?;
        }
        data.write_all_at(&header, 0)?;
        data.sync_all()?;
        directory.sync_all()?;
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        File::open(parent)?.sync_all()?;
        Self::load(path, directory, lock, data)
    }

    /// Opens an existing collection and replays a committed log if present.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref();
        let directory = File::open(path)?;
        let lock = Self::lock(path)?;
        let data = OpenOptions::new().read(true).write(true).open(path.join("index"))?;
        let mut index = Self::load(path, directory, lock, data)?;
        index.recover()?;
        Ok(index)
    }

    fn load(path: &Path, directory: File, lock: File, data: File) -> io::Result<Self> {
        let mut header = [0; HEADER as usize];
        data.read_exact_at(&mut header, 0)?;
        let sets = u32::from_le_bytes(header[8..12].try_into().unwrap());
        let (legacy, narrow) = match &header[..8] {
            id if id == MAGIC && header[12] == 0 => (true, false),
            id if id == NARROW_MAGIC && header[12] == 0 => (true, true),
            id if id == SHARDED_MAGIC && header[12] <= 1 => (false, header[12] != 0),
            _ => return Err(invalid("invalid index magic or format")),
        };
        if sets == 0 || header[13..] != [0; 3] {
            return Err(invalid("invalid index header"));
        }
        let legacy = if legacy {
            let start = HEADER + 8 * u64::from(sets);
            Some(Arc::new(IndexFile::existing(data, start, narrow, false)?))
        } else {
            if data.metadata()?.len() != HEADER {
                return Err(invalid("invalid index manifest length"));
            }
            None
        };
        Ok(Self {
            directory,
            path: path.to_path_buf(),
            _lock: lock,
            sets,
            narrow,
            poisoned: false,
            legacy,
            cache: Mutex::new(BTreeMap::new()),
        })
    }

    fn lock(path: &Path) -> io::Result<File> {
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(false)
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

    fn validate_set(&self, set: u32) -> io::Result<()> {
        if set >= self.sets {
            return Err(bad_input("set ID is outside the root directory"));
        }
        Ok(())
    }

    fn root_offset(&self, set: u32) -> u64 {
        if self.legacy.is_some() { HEADER + 8 * u64::from(set) } else { HEADER }
    }

    fn set_path(&self, set: u32) -> std::path::PathBuf {
        self.path.join(format!("set-{set:08x}.idx"))
    }

    fn lookup(&self, set: u32) -> io::Result<Option<Arc<IndexFile>>> {
        if let Some(file) = &self.legacy {
            return Ok(Some(Arc::clone(file)));
        }
        let mut cache = self.cache.lock().map_err(|_| io::Error::other("index cache lock poisoned"))?;
        if let Some(file) = cache.get(&set) {
            return Ok(Some(Arc::clone(file)));
        }
        let data = match File::open(self.set_path(set)) {
            Ok(data) => data,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(err),
        };
        let file = Arc::new(IndexFile::existing(data, SET_START, self.narrow, false)?);
        if cache.len() == CACHE_CAPACITY {
            cache.pop_first();
        }
        cache.insert(set, Arc::clone(&file));
        Ok(Some(file))
    }

    /// Inserts one key into a set.
    pub fn insert(&mut self, set: u32, key: u64) -> io::Result<()> {
        self.insert_batch([(set, key)])
    }

    /// Atomically inserts (set ID, key) pairs. Duplicate pairs are idempotent.
    pub fn insert_batch(&mut self, entries: impl IntoIterator<Item = (u32, u64)>) -> io::Result<()> {
        self.ready()?;
        if let Some(file) = &self.legacy {
            let mut edit = file.edit();
            for (set, key) in entries {
                self.validate_set(set)?;
                edit.add(self.root_offset(set), key)?;
            }
            let (end, writes) = (edit.end, edit.writes);
            if writes.is_empty() {
                return Ok(());
            }
            self.poisoned = true;
            self.publish(&encode_log(end, &writes))?;
            self.apply_legacy(end, &writes)?;
        } else {
            let mut grouped = BTreeMap::<u32, Vec<u64>>::new();
            for (set, key) in entries {
                self.validate_set(set)?;
                grouped.entry(set).or_default().push(key);
            }
            let batch = self.stage(grouped)?;
            if batch.is_empty() {
                return Ok(());
            }
            self.poisoned = true;
            self.publish(&encode_batch(&batch))?;
            self.apply_batch(&batch)?;
        }
        self.clear_log()?;
        self.poisoned = false;
        Ok(())
    }

    fn stage(&self, grouped: BTreeMap<u32, Vec<u64>>) -> io::Result<Batch> {
        let mut batch = Batch::new();
        for (set, keys) in grouped {
            let file = match File::open(self.set_path(set)) {
                Ok(data) => IndexFile::existing(data, SET_START, self.narrow, false)?,
                Err(err) if err.kind() == io::ErrorKind::NotFound => IndexFile::missing(self.narrow),
                Err(err) => return Err(err),
            };
            let mut edit = file.edit();
            for key in keys {
                edit.add(HEADER, key)?;
            }
            if !edit.writes.is_empty() {
                batch.insert(set, (edit.end, edit.writes));
            }
        }
        Ok(batch)
    }

    fn apply_legacy(&mut self, end: u64, writes: &Writes) -> io::Result<()> {
        let file = Arc::get_mut(self.legacy.as_mut().unwrap()).unwrap();
        file.mapping.take();
        file.apply(end, writes)
    }

    fn apply_batch(&mut self, batch: &Batch) -> io::Result<()> {
        for (&set, (end, writes)) in batch {
            self.cache.get_mut().map_err(|_| io::Error::other("index cache lock poisoned"))?.remove(&set);
            let data = OpenOptions::new().read(true).write(true).create(true).truncate(false)
                .open(self.set_path(set))?;
            let mut file = IndexFile::existing(data, SET_START, self.narrow, true)?;
            if *end < file.end {
                return Err(invalid("redo would truncate a set file"));
            }
            file.apply(*end, writes)?;
        }
        // Make new set files durable before removing the only redo record.
        self.directory.sync_all()
    }

    pub fn contains(&self, set: u32, key: u64) -> io::Result<bool> {
        self.ready()?;
        self.validate_set(set)?;
        let Some(file) = self.lookup(set)? else { return Ok(false) };
        let link = file.read_root(self.root_offset(set))?;
        if link.0 == 0 { Ok(false) } else { file.contains_node(link, 0, key) }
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
        self.validate_set(a)?;
        self.validate_set(b)?;
        if output.is_empty() {
            return Ok(0);
        }
        let left_file = self.lookup(a)?;
        let right_file = if a == b { None } else { self.lookup(b)? };
        let Some(left) = left_file.as_ref() else { return Ok(0) };
        let right = if a == b { left } else {
            let Some(right) = right_file.as_ref() else { return Ok(0) };
            right
        };
        let left_view = left.view()?;
        let right_view = right.view()?;
        let a = left_view.root(self.root_offset(a))?;
        let b = right_view.root(self.root_offset(b))?;
        if a.0 == 0 || b.0 == 0 {
            return Ok(0);
        }
        let mut query = Query {
            order,
            output,
            count: 0,
        };
        query.nodes(left_view, right_view, a, b, 0, 0)?;
        Ok(query.count)
    }

    /// Writes up to `output.len()` distinct IDs satisfying a disjunction of conjunctions.
    ///
    /// Every inner vector is an AND of set IDs and the outer slice is an OR.
    /// An empty outer slice matches nothing. Empty clauses and out-of-range
    /// set IDs return `InvalidInput`, even when the output buffer is empty.
    pub fn search_dnf(
        &self,
        clauses: &[Vec<u32>],
        order: Order,
        output: &mut [u64],
    ) -> io::Result<usize> {
        self.ready()?;
        let mut term_indices = BTreeMap::new();
        let mut terms = Vec::new();
        let mut indexed_clauses = Vec::with_capacity(clauses.len());
        for clause in clauses {
            if clause.is_empty() {
                return Err(bad_input("DNF clauses must contain at least one set"));
            }
            let mut indices = Vec::with_capacity(clause.len());
            for &set in clause {
                self.validate_set(set)?;
                let index = *term_indices.entry(set).or_insert_with(|| {
                    terms.push(set);
                    terms.len() - 1
                });
                indices.push(index);
            }
            indexed_clauses.push(indices);
        }
        if clauses.is_empty() || output.is_empty() {
            return Ok(0);
        }

        let files: Vec<_> = terms.iter().map(|&set| self.lookup(set)).collect::<io::Result<_>>()?;
        // Ten 6-bit levels plus the final 4-bit mask.
        let mut levels = vec![vec![DnfNode::Empty; terms.len()]; 11];
        for ((root, set), file) in levels[0].iter_mut().zip(terms).zip(&files) {
            if let Some(file) = file {
                let view = file.view()?;
                let link = view.root(self.root_offset(set))?;
                if link.0 != 0 {
                    *root = DnfNode::Branch(view.node(link, 0)?);
                }
            }
        }
        let mut query = DnfQuery {
            clauses: &indexed_clauses,
            order,
            output,
            count: 0,
        };
        query.visit(&mut levels, 0, 0)?;
        Ok(query.count)
    }

    fn publish(&self, bytes: &[u8]) -> io::Result<()> {
        let path = self.path.join(TEMP_NAME);
        let mut file = OpenOptions::new().write(true).create_new(true).open(&path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(path, self.path.join(LOG_NAME))?;
        self.directory.sync_all()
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
        let bytes = match fs::read(self.path.join(LOG_NAME)) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(err) => return Err(err),
        };
        if let Some(file) = &self.legacy {
            let (end, writes) = decode_log(&bytes, file.start, file.end, file.narrow, file.file_limit())?;
            self.apply_legacy(end, &writes)?;
        } else {
            let batch = decode_batch(&bytes, self.sets, self.narrow)?;
            self.apply_batch(&batch)?;
        }
        self.clear_log()
    }
}

impl IndexFile {
    fn existing(data: File, start: u64, narrow: bool, allow_empty: bool) -> io::Result<Self> {
        let end = data.metadata()?.len();
        let limit = if narrow { NARROW_LIMIT } else { PAYLOAD };
        if (end < start && !(allow_empty && end == 0)) || end > limit || end % 8 != 0 {
            return Err(invalid("invalid index length"));
        }
        Ok(Self { data: Some(data), start, end, narrow, mapping: OnceLock::new() })
    }

    fn missing(narrow: bool) -> Self {
        Self { data: None, start: SET_START, end: SET_START, narrow, mapping: OnceLock::new() }
    }

    fn edit(&self) -> Edit<'_> {
        Edit { storage: self, writes: BTreeMap::new(), end: self.end }
    }

    fn read_root(&self, at: u64) -> io::Result<Link> {
        let mut bytes = [0; 8];
        if let Some(data) = &self.data {
            data.read_exact_at(&mut bytes, at)?;
        }
        decode_root(&bytes)
    }

    fn view(&self) -> io::Result<ReadView<'_>> {
        Ok(ReadView { file: self, bytes: self.mapped_bytes()? })
    }

    fn slot_width(&self, depth: u32) -> u64 {
        if self.narrow && depth >= 30 { 4 } else { 8 }
    }

    fn file_limit(&self) -> u64 {
        if self.narrow { NARROW_LIMIT } else { PAYLOAD }
    }

    fn node_length(&self, link: Link, depth: u32, end: u64) -> io::Result<usize> {
        let start = link.payload();
        let length = 8 + self.slot_width(depth) * link.capacity() as u64;
        if !matches!(link.tag(), 1 | 2) || start < self.start || start % 8 != 0 || start + length > end {
            return Err(invalid("node offset is outside the index"));
        }
        Ok(length as usize)
    }

    fn read_node(
        &self,
        link: Link,
        depth: u32,
        end: u64,
        overlay: Option<&BTreeMap<u64, Word>>,
    ) -> io::Result<Node> {
        let start = link.payload();
        let bytes = self.node_length(link, depth, end)?;
        let stop = start + bytes as u64;
        let mut buf = [0; (DENSE_CAPACITY + 1) * 8];
        let existing = self.end.saturating_sub(start).min(bytes as u64) as usize;
        if existing != 0 {
            self.data.as_ref().unwrap().read_exact_at(&mut buf[..existing], start)?;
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
        for (slot, bytes) in buf[8..bytes].chunks_exact(self.slot_width(depth) as usize).enumerate() {
            node.links[slot] = decode_link(bytes);
        }
        Ok(node)
    }

    fn contains_node(&self, link: Link, depth: u32, key: u64) -> io::Result<bool> {
        let node = self.read_node(link, depth, self.end, None)?;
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

    fn mapped_bytes(&self) -> io::Result<&[u8]> {
        if self.mapping.get().is_none() {
            let _ = self.mapping.set(Mapping::new(self.data.as_ref().unwrap(), self.end)?);
        }
        Ok(self.mapping.get().unwrap().bytes())
    }

    fn mapped_node<'a>(&'a self, source: ReadView<'a>, link: Link, depth: u32) -> io::Result<MappedNode<'a>> {
        let length = self.node_length(link, depth, self.end)?;
        let at = link.payload() as usize;
        let bytes = &source.bytes[at..at + length];
        let bitmap = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let dense = link.tag() == 2;
        if bitmap == 0 || (!dense && bitmap.count_ones() as usize > SMALL_CAPACITY) {
            return Err(invalid("invalid node bitmap"));
        }
        Ok(MappedNode { source, bitmap, slots: &bytes[8..], width: self.slot_width(depth) as usize, dense })
    }

    fn apply(&mut self, end: u64, writes: &BTreeMap<u64, Word>) -> io::Result<()> {
        let data = self.data.as_ref().unwrap();
        if end != self.end {
            data.set_len(end)?;
        }
        let mut start = 0;
        let mut run = Vec::new();
        for (&offset, word) in writes {
            if start + run.len() as u64 != offset || run.len() >= 64 * 1024 {
                if !run.is_empty() {
                    data.write_all_at(&run, start)?;
                }
                run.clear();
                start = offset;
            }
            run.extend_from_slice(word.bytes());
        }
        if !run.is_empty() {
            data.write_all_at(&run, start)?;
        }
        data.sync_data()?;
        self.end = end;
        Ok(())
    }

}

unsafe extern "C" {
    fn mmap(address: *mut c_void, length: usize, protection: c_int, flags: c_int,
            fd: c_int, offset: c_long) -> *mut c_void;
    fn munmap(address: *mut c_void, length: usize) -> c_int;
}

struct Mapping {
    address: NonNull<u8>,
    length: usize,
}

// The mapping is read-only. Storage drops it before mutating the exclusively opened file.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    fn new(file: &File, end: u64) -> io::Result<Self> {
        let length = usize::try_from(end).ok().filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| io::Error::other("index is too large to map"))?;
        const PROT_READ: c_int = 1;
        const MAP_PRIVATE: c_int = 2;
        let address = unsafe { mmap(std::ptr::null_mut(), length, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if address as usize == usize::MAX {
            return Err(io::Error::last_os_error());
        }
        let Some(address) = NonNull::new(address.cast()) else {
            unsafe { munmap(address, length) };
            return Err(io::Error::other("index mapped at null address"));
        };
        Ok(Self { address, length })
    }

    fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.address.as_ptr(), self.length) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe { munmap(self.address.as_ptr().cast(), self.length) };
    }
}

#[derive(Clone, Copy)]
struct ReadView<'a> {
    file: &'a IndexFile,
    bytes: &'a [u8],
}

impl<'a> ReadView<'a> {
    fn root(self, at: u64) -> io::Result<Link> {
        let at = at as usize;
        decode_root(&self.bytes[at..at + 8])
    }

    fn node(self, link: Link, depth: u32) -> io::Result<MappedNode<'a>> {
        self.file.mapped_node(self, link, depth)
    }

    fn contains_child(self, child: Link, depth: u32, suffix: u64) -> io::Result<bool> {
        validate_child(child, depth)?;
        match child.tag() {
            0 => Ok(child.payload() == suffix),
            3 => Ok(child.payload() & (1 << suffix) != 0),
            _ => {
                let node = self.node(child, depth)?;
                let shift = 58 - depth;
                let branch = (suffix >> shift) as usize;
                if node.bitmap & (1u64 << branch) == 0 {
                    return Ok(false);
                }
                self.contains_child(node.child(branch), depth + 6, suffix & ((1u64 << shift) - 1))
            }
        }
    }
}

#[derive(Clone, Copy)]
struct MappedNode<'a> {
    source: ReadView<'a>,
    bitmap: u64,
    slots: &'a [u8],
    width: usize,
    dense: bool,
}

impl MappedNode<'_> {
    fn child(&self, branch: usize) -> Link {
        let slot = if self.dense {
            branch
        } else {
            (self.bitmap & ((1u64 << branch) - 1)).count_ones() as usize
        };
        let start = slot * self.width;
        decode_link(&self.slots[start..start + self.width])
    }
}

struct Query<'a> {
    order: Order,
    output: &'a mut [u64],
    count: usize,
}

impl<'a> Query<'a> {
    fn emit(&mut self, key: u64) {
        self.output[self.count] = key;
        self.count += 1;
    }

    fn nodes(
        &mut self, left: ReadView<'_>, right: ReadView<'_>, a: Link, b: Link, depth: u32, prefix: u64,
    ) -> io::Result<()> {
        let first = left.node(a, depth)?;
        let second = if a == b && std::ptr::eq(left.file, right.file) {
            first
        } else {
            right.node(b, depth)?
        };
        let mut shared = first.bitmap & second.bitmap;
        while shared != 0 && self.count < self.output.len() {
            let branch = self.order.take(&mut shared);
            let prefix = prefix | ((branch as u64) << (58 - depth));
            let a_child = first.child(branch);
            let b_child = second.child(branch);
            let depth = depth + 6;
            validate_child(a_child, depth)?;
            validate_child(b_child, depth)?;
            match (a_child.tag(), b_child.tag()) {
                (0, _) => {
                    if right
                        .contains_child(b_child, depth, a_child.payload())?
                    {
                        self.emit(prefix | a_child.payload());
                    }
                }
                (_, 0) => {
                    if left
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
                _ => self.nodes(left, right, a_child, b_child, depth, prefix)?,
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum DnfNode<'a> {
    Empty,
    Leaf(u64),
    Branch(MappedNode<'a>),
    Terminal(u64),
}

impl DnfNode<'_> {
    fn bitmap(self, shift: u32) -> u64 {
        match self {
            Self::Empty => 0,
            Self::Leaf(suffix) => 1 << (suffix >> shift),
            Self::Branch(node) => node.bitmap,
            Self::Terminal(mask) => mask,
        }
    }
}

struct DnfQuery<'a> {
    clauses: &'a [Vec<usize>],
    order: Order,
    output: &'a mut [u64],
    count: usize,
}

impl<'a> DnfQuery<'a> {
    fn visit(
        &mut self,
        levels: &mut [Vec<DnfNode<'a>>],
        depth: u32,
        prefix: u64,
    ) -> io::Result<()> {
        let (nodes, remaining) = levels.split_first_mut().unwrap();
        let shift = 58u32.saturating_sub(depth);
        let mut matches = self.clauses.iter().fold(0, |union, clause| {
            union | clause.iter().fold(!0, |intersection, &term| {
                intersection & nodes[term].bitmap(shift)
            })
        });

        // Here each bit denotes one complete ID, so the mask is exact.
        if depth == 60 {
            while matches != 0 && self.count < self.output.len() {
                self.output[self.count] = prefix | self.order.take(&mut matches) as u64;
                self.count += 1;
            }
            return Ok(());
        }

        while matches != 0 && self.count < self.output.len() {
            let branch = self.order.take(&mut matches);
            for (&node, child) in nodes.iter().zip(&mut remaining[0]) {
                *child = if node.bitmap(shift) & (1 << branch) == 0 {
                    DnfNode::Empty
                } else {
                    match node {
                        DnfNode::Leaf(suffix) => DnfNode::Leaf(suffix & ((1 << shift) - 1)),
                        DnfNode::Branch(node) => {
                            let link = node.child(branch);
                            validate_child(link, depth + 6)?;
                            match link.tag() {
                                0 => DnfNode::Leaf(link.payload()),
                                3 => DnfNode::Terminal(link.payload()),
                                _ => DnfNode::Branch(
                                    node.source.node(link, depth + 6)?,
                                ),
                            }
                        }
                        _ => unreachable!("only branches and leaves have children"),
                    }
                };
            }
            self.visit(remaining, depth + 6, prefix | ((branch as u64) << shift))?;
        }
        Ok(())
    }
}

fn encode_log(end: u64, writes: &Writes) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(LOG_MAGIC);
    bytes.extend_from_slice(&end.to_le_bytes());
    for (&offset, word) in writes {
        bytes.extend_from_slice(&offset.to_le_bytes());
        bytes.push(word.width);
        bytes.extend_from_slice(word.bytes());
    }
    bytes.extend_from_slice(&checksum(&bytes).to_le_bytes());
    bytes
}

fn encode_batch(batch: &Batch) -> Vec<u8> {
    let mut bytes = BATCH_MAGIC.to_vec();
    for (&set, (end, writes)) in batch {
        let log = encode_log(*end, writes);
        bytes.extend_from_slice(&set.to_le_bytes());
        bytes.extend_from_slice(&(log.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&log);
    }
    bytes.extend_from_slice(&checksum(&bytes).to_le_bytes());
    bytes
}

fn decode_batch(bytes: &[u8], sets: u32, narrow: bool) -> io::Result<Batch> {
    if bytes.len() < 12 || &bytes[..8] != BATCH_MAGIC {
        return Err(invalid("invalid batch redo header"));
    }
    let (payload, trailer) = bytes.split_at(bytes.len() - 4);
    if checksum(payload) != u32::from_le_bytes(trailer.try_into().unwrap()) {
        return Err(invalid("batch redo checksum mismatch"));
    }
    let mut entries = &payload[8..];
    let mut batch = Batch::new();
    let limit = if narrow { NARROW_LIMIT } else { PAYLOAD };
    while !entries.is_empty() {
        if entries.len() < 12 {
            return Err(invalid("truncated batch redo entry"));
        }
        let set = u32::from_le_bytes(entries[..4].try_into().unwrap());
        let length = usize::try_from(u64::from_le_bytes(entries[4..12].try_into().unwrap()))
            .map_err(|_| invalid("invalid batch redo length"))?;
        let (log, rest) = entries[12..].split_at_checked(length)
            .ok_or_else(|| invalid("truncated set redo record"))?;
        if set >= sets || batch.contains_key(&set) {
            return Err(invalid("invalid set in batch redo"));
        }
        batch.insert(set, decode_log(log, SET_START, SET_START, narrow, limit)?);
        entries = rest;
    }
    if batch.is_empty() {
        return Err(invalid("empty batch redo"));
    }
    Ok(batch)
}

fn decode_log(
    bytes: &[u8],
    start: u64,
    current_end: u64,
    narrow: bool,
    limit: u64,
) -> io::Result<(u64, BTreeMap<u64, Word>)> {
    if bytes.len() < 28 || &bytes[..8] != LOG_MAGIC {
        return Err(invalid("invalid redo header"));
    }
    let (payload, trailer) = bytes.split_at(bytes.len() - 4);
    if checksum(payload) != u32::from_le_bytes(trailer.try_into().unwrap()) {
        return Err(invalid("redo checksum mismatch"));
    }
    let end = u64::from_le_bytes(payload[8..16].try_into().unwrap());
    if end < current_end || end > limit || end % 8 != 0 {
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
        let valid_width = match width {
            8 => offset % 8 == 0,
            2 | 4 if narrow => offset >= start && offset % 4 == 0,
            2 => offset >= start && offset % 8 == 0,
            _ => false,
        };
        if !valid_width
            || offset < HEADER
            || offset < previous
            || offset.checked_add(u64::from(width)).is_none_or(|stop| stop > end)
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
        previous = offset + u64::from(width);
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
        let mut index = Storage::create_with_slots(&dir.0, 2, true, true)?;
        let first = u64::MAX - 15;
        index.insert_batch([(0, first), (0, first + 1)])?;
        let before = fs::read(dir.0.join("index"))?;
        let mut edit = Edit {
            storage: index.legacy.as_deref().unwrap(),
            writes: BTreeMap::new(),
            end: index.legacy.as_ref().unwrap().end,
        };
        edit.add(index.root_offset(0), first + 9)?;
        assert_eq!(edit.end, index.legacy.as_ref().unwrap().end);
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
            storage: index.legacy.as_deref().unwrap(),
            writes: BTreeMap::new(),
            end: index.legacy.as_ref().unwrap().end,
        };
        edit.add(index.root_offset(0), first + 9)?;
        assert!(edit.writes.is_empty());
        Ok(())
    }

    #[test]
    fn promotion_keeps_existing_links_and_root_directly_addressable() -> io::Result<()> {
        let dir = TestDir::new();
        let mut index = Storage::create_with_slots(&dir.0, 2, true, true)?;
        let branches = [63, 37, 4, 12, 0, 35, 7, 19, 3];
        let keys = branches.map(|branch| (branch << 58) | 3);
        let pairs = |key| [(0, key), (1, key)];
        index.insert_batch(keys[..8].iter().copied().flat_map(pairs))?;
        let old = index.legacy.as_ref().unwrap().read_root(index.root_offset(0))?;
        assert_eq!(old.tag(), 1);
        index.insert_batch(pairs(keys[8]))?;
        let root = index.legacy.as_ref().unwrap().read_root(index.root_offset(0))?;
        assert_eq!(root.tag(), 2);
        assert!(root.payload() > old.payload());
        drop(index);
        let index = Storage::open(&dir.0)?;
        assert_eq!(index.legacy.as_ref().unwrap().read_root(index.root_offset(0))?, root);
        for key in keys {
            assert!(index.contains(0, key)?);
            assert!(!index.contains(0, key + 1)?);
        }
        Ok(())
    }

    #[test]
    fn compact_node_shifts_links_containing_staged_mask_changes() -> io::Result<()> {
        let dir = TestDir::new();
        let mut index = Storage::create_with_slots(&dir.0, 2, true, true)?;
        index.insert_batch([(0, 32), (0, 33)])?;
        let end = index.legacy.as_ref().unwrap().end;
        index.insert_batch([(0, 39), (0, 0), (0, 38)])?;
        assert_eq!(index.legacy.as_ref().unwrap().end, end);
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
        let mut index = Storage::create_with_slots(&dir.0, 3, true, true)?;
        index.insert_batch([(0, 0), (1, 0), (0, 1), (1, 1)])?;
        let mut edit = Edit {
            storage: index.legacy.as_deref().unwrap(),
            writes: BTreeMap::new(),
            end: index.legacy.as_ref().unwrap().end,
        };
        edit.add(index.root_offset(0), 2)?;
        edit.add(index.root_offset(1), 2)?;
        edit.add(index.root_offset(2), u64::MAX)?;
        let (end, writes) = (edit.end, edit.writes);
        index.publish(&encode_log(end, &writes))?;
        // Simulate failure after extending the file and writing only one field.
        index.legacy.as_ref().unwrap().data.as_ref().unwrap().set_len(end)?;
        let (&offset, word) = writes.first_key_value().unwrap();
        index.legacy.as_ref().unwrap().data.as_ref().unwrap().write_all_at(word.bytes(), offset)?;
        index.legacy.as_ref().unwrap().data.as_ref().unwrap().sync_data()?;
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
    fn narrow_redo_replays_adjacent_slots_after_a_mapped_query() -> io::Result<()> {
        let dir = TestDir::new();
        let mut index = Storage::create_with_slots(&dir.0, 2, true, true)?;
        index.insert_batch([(0, 0), (0, 16), (1, 0), (1, 16)])?;
        let mut out = [0; 4];
        assert_eq!(index.intersection(0, 1, Order::Ascending, &mut out)?, 2);
        index.insert_batch([(0, 32), (1, 32)])?;
        assert_eq!(index.intersection(0, 1, Order::Ascending, &mut out)?, 3);
        let mut edit = Edit {
            storage: index.legacy.as_deref().unwrap(),
            writes: BTreeMap::new(),
            end: index.legacy.as_ref().unwrap().end,
        };
        edit.add(index.root_offset(0), 48)?;
        edit.add(index.root_offset(0), 64)?;
        edit.add(index.root_offset(1), 48)?;
        edit.add(index.root_offset(1), 64)?;
        let (end, writes) = (edit.end, edit.writes);
        assert!(writes.iter().any(|(&offset, word)| offset % 8 == 4 && word.width == 4));
        index.publish(&encode_log(end, &writes))?;
        drop(index);
        let index = Storage::open(&dir.0)?;
        assert_eq!(index.intersection(0, 1, Order::Descending, &mut out)?, 4);
        assert_eq!(out, [64, 48, 32, 16]);
        Ok(())
    }

    #[test]
    fn bad_batch_does_not_change_the_index() -> io::Result<()> {
        let dir = TestDir::new();
        let mut index = Storage::create_with_slots(&dir.0, 2, true, true)?;
        assert!(index.insert_batch([(0, 0), (1, 0), (2, 1)]).is_err());
        assert!(!index.contains(0, 0)?);
        assert!(!index.contains(1, 0)?);
        assert_eq!(index.legacy.as_ref().unwrap().end, index.legacy.as_ref().unwrap().start);
        Ok(())
    }

    #[test]
    fn corrupt_redo_is_rejected() -> io::Result<()> {
        let dir = TestDir::new();
        let index = Storage::create_with_slots(&dir.0, 1, true, true)?;
        let mut edit = Edit {
            storage: index.legacy.as_deref().unwrap(),
            writes: BTreeMap::new(),
            end: index.legacy.as_ref().unwrap().end,
        };
        edit.add(index.root_offset(0), 42)?;
        index.publish(&encode_log(edit.end, &edit.writes))?;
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
    fn narrow_limit_is_per_set_file() -> io::Result<()> {
        let dir = TestDir::new();
        let mut index = Storage::create(&dir.0, u32::MAX)?;
        assert_eq!(fs::metadata(dir.0.join("index"))?.len(), HEADER);
        assert!(!index.set_path(0).exists());
        assert!(!index.contains(u32::MAX - 1, 7)?);
        index.insert(0, 0)?;
        OpenOptions::new()
            .write(true)
            .open(index.set_path(0))?
            .set_len(NARROW_LIMIT)?;
        let error = index.insert_batch([(1, 7), (0, 1)]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Other);
        assert!(!index.set_path(1).exists());
        assert!(!index.contains(0, 1)?);
        index.insert(1, 7)?;
        assert_eq!(fs::metadata(index.set_path(0))?.len(), NARROW_LIMIT);
        assert!(fs::metadata(index.set_path(1))?.len() > SET_START);
        drop(index);
        let index = Storage::open(&dir.0)?;
        assert!(index.contains(0, 0)?);
        assert!(index.contains(1, 7)?);
        Ok(())
    }

    #[test]
    fn one_redo_record_recovers_a_batch_across_set_files() -> io::Result<()> {
        let dir = TestDir::new();
        let mut index = Storage::create(&dir.0, 3)?;
        index.insert_batch([(0, 17), (1, 18)])?;
        let mut out = [0; 4];
        assert_eq!(index.intersection(0, 1, Order::Ascending, &mut out)?, 0);
        let batch = index.stage(BTreeMap::from([(0, vec![42]), (1, vec![42]), (2, vec![42])]))?;
        index.publish(&encode_batch(&batch))?;
        let data = OpenOptions::new().read(true).write(true).open(index.set_path(0))?;
        let (end, writes) = &batch[&0];
        IndexFile::existing(data, SET_START, true, false)?.apply(*end, writes)?;
        // The last file was created but its contents did not reach disk.
        File::create(index.set_path(2))?;
        drop(index);
        let mut index = Storage::open(&dir.0)?;
        assert_eq!(index.intersection(0, 1, Order::Ascending, &mut out)?, 1);
        assert_eq!(out[0], 42);
        assert!(index.contains(2, 42)?);
        assert!(!dir.0.join(LOG_NAME).exists());
        index.insert_batch([(0, 43), (1, 43)])?;
        assert_eq!(
            index.search_dnf(&[vec![0, 1], vec![2]], Order::Descending, &mut out)?,
            2
        );
        assert_eq!(&out[..2], &[43, 42]);
        Ok(())
    }

    #[test]
    fn dnf_matches_sets_in_both_formats() -> io::Result<()> {
        let sets = [
            vec![0, 17, 19, 32, 1 << 30, u64::MAX],
            vec![1, 17, 19, 50, (1 << 30) + 1, u64::MAX],
            vec![2, 17, 19, 33, 90, u64::MAX - 1],
            vec![17, 33, 91, u64::MAX],
            vec![],
        ];
        let expressions = [
            vec![],
            vec![vec![0, 1]],
            vec![vec![0, 1], vec![2, 3], vec![3]],
            vec![vec![0], vec![1], vec![2], vec![3]],
            vec![vec![4, 1], vec![4]],
            vec![vec![0, 0], vec![0], vec![0, 0]],
        ];
        let keys: BTreeSet<_> = sets.iter().flatten().copied().collect();
        for create_wide in [false, true] {
            let dir = TestDir::new();
            let mut index = if create_wide {
                Storage::create_wide(&dir.0, sets.len() as u32)?
            } else {
                Storage::create(&dir.0, sets.len() as u32)?
            };
            index.insert_batch(sets.iter().enumerate().flat_map(|(set, keys)| {
                keys.iter().map(move |&id| (set as u32, id))
            }))?;
            drop(index);
            let index = Storage::open(&dir.0)?;
            for clauses in &expressions {
                let mut expected: Vec<_> = keys
                    .iter()
                    .copied()
                    .filter(|id| clauses.iter().any(|clause| {
                        clause.iter().all(|&set| sets[set as usize].contains(id))
                    }))
                    .collect();
                for order in [Order::Ascending, Order::Descending] {
                    for limit in [0, 1, 3, keys.len()] {
                        let mut output = vec![0; limit];
                        let count = index.search_dnf(clauses, order, &mut output)?;
                        assert_eq!(&output[..count], &expected[..expected.len().min(limit)]);
                    }
                    expected.reverse();
                }
            }
            for invalid in [vec![vec![0], vec![]], vec![vec![5]]] {
                assert_eq!(
                    index.search_dnf(&invalid, Order::Ascending, &mut []).unwrap_err().kind(),
                    io::ErrorKind::InvalidInput
                );
            }
        }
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
