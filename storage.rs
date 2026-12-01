//! Insert-only, file-backed collection of BitmapTrie sets.
//! Requires Unix and Rust 1.89 or later.
//!
//! Each set stores u64 keys and is selected by a u32 ID smaller than the
//! capacity specified at creation. A node link carries a byte offset into
//! the same data file. The occupancy bitmap selects a packed slot by rank
//! or a dense slot directly. Keys that share their first 60 bits can share
//! an inline 16-bit terminal mask. New indexes use 32-bit slots after the
//! first 30 prefix bits and support files up to 8 GiB. The original wide
//! format can still be opened or created explicitly.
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
use std::ffi::{c_int, c_long, c_void};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::ptr::NonNull;
use std::sync::OnceLock;
use std::path::Path;

const MAGIC: &[u8; 8] = b"BTRIDX01";
const NARROW_MAGIC: &[u8; 8] = b"BTRIDX02";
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
    data: File,
    directory: File,
    path: std::path::PathBuf,
    _lock: File,
    sets: u32,
    start: u64,
    end: u64,
    poisoned: bool,
    narrow: bool,
    mapping: OnceLock<Mapping>,
}

impl Storage {
    /// Creates an index in a new directory. The parent directory must exist.
    pub fn create(path: impl AsRef<Path>, set_capacity: u32) -> io::Result<Self> {
        Self::create_with_slots(path, set_capacity, true)
    }

    /// Creates an index using the original 64-bit slot format at every depth.
    pub fn create_wide(path: impl AsRef<Path>, set_capacity: u32) -> io::Result<Self> {
        Self::create_with_slots(path, set_capacity, false)
    }

    fn create_with_slots(path: impl AsRef<Path>, set_capacity: u32, narrow: bool) -> io::Result<Self> {
        if set_capacity == 0 {
            return Err(bad_input("set_capacity must be positive"));
        }
        let start = HEADER + 8 * u64::from(set_capacity);
        if narrow && start > NARROW_LIMIT {
            return Err(bad_input("root directory exceeds narrow index size limit"));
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
        let mut header = [0; HEADER as usize];
        header[..8].copy_from_slice(if narrow { NARROW_MAGIC } else { MAGIC });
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
            narrow,
            mapping: OnceLock::new(),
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
        let narrow = match &header[..8] {
            id if id == MAGIC => false,
            id if id == NARROW_MAGIC => true,
            _ => return Err(invalid("invalid index magic")),
        };
        if sets == 0 || header[12..] != [0; 4] {
            return Err(invalid("invalid index header"));
        }
        let start = HEADER + 8 * u64::from(sets);
        let end = data.metadata()?.len();
        if end < start || end > (if narrow { NARROW_LIMIT } else { PAYLOAD }) || end % 8 != 0 {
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
            narrow,
            mapping: OnceLock::new(),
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
        decode_root(&bytes)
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
        for (slot, bytes) in buf[8..bytes].chunks_exact(self.slot_width(depth) as usize).enumerate() {
            node.links[slot] = decode_link(bytes);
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
        self.mapping.take();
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

    /// Writes up to output.len() common IDs in order and returns the number written.
    pub fn intersection(
        &self,
        a: u32,
        b: u32,
        order: Order,
        output: &mut [u64],
    ) -> io::Result<usize> {
        self.ready()?;
        let a = self.root_offset(a)? as usize;
        let b = self.root_offset(b)? as usize;
        if output.is_empty() {
            return Ok(0);
        }
        let bytes = self.mapped_bytes()?;
        let a = decode_root(&bytes[a..a+8])?;
        let b = decode_root(&bytes[b..b+8])?;
        if a.0 == 0 || b.0 == 0 {
            return Ok(0);
        }
        let mut query = Query {
            storage: self,
            bytes,
            order,
            output,
            count: 0,
        };
        query.nodes(a, b, 0, 0)?;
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
        let mut root_offsets = Vec::new();
        let mut indexed_clauses = Vec::with_capacity(clauses.len());
        for clause in clauses {
            if clause.is_empty() {
                return Err(bad_input("DNF clauses must contain at least one set"));
            }
            let mut indices = Vec::with_capacity(clause.len());
            for &set in clause {
                let offset = self.root_offset(set)? as usize;
                let index = *term_indices.entry(set).or_insert_with(|| {
                    root_offsets.push(offset);
                    root_offsets.len() - 1
                });
                indices.push(index);
            }
            indexed_clauses.push(indices);
        }
        if clauses.is_empty() || output.is_empty() {
            return Ok(0);
        }

        let bytes = self.mapped_bytes()?;
        // Ten 6-bit levels plus the final 4-bit mask. Each level reuses its
        // buffers across sibling branches.
        let mut levels = vec![vec![DnfNode::Empty; root_offsets.len()]; 11];
        for (root, offset) in levels[0].iter_mut().zip(root_offsets) {
            let link = decode_root(&bytes[offset..offset + 8])?;
            if link.0 != 0 {
                *root = DnfNode::Branch(self.mapped_node(bytes, link, 0)?);
            }
        }
        let mut query = DnfQuery {
            storage: self,
            bytes,
            clauses: &indexed_clauses,
            order,
            output,
            count: 0,
        };
        query.visit(&mut levels, 0, 0)?;
        Ok(query.count)
    }

    fn mapped_bytes(&self) -> io::Result<&[u8]> {
        if self.mapping.get().is_none() {
            let _ = self.mapping.set(Mapping::new(&self.data, self.end)?);
        }
        Ok(self.mapping.get().unwrap().bytes())
    }

    fn mapped_node<'a>(&self, bytes: &'a [u8], link: Link, depth: u32) -> io::Result<MappedNode<'a>> {
        let length = self.node_length(link, depth, self.end)?;
        let at = link.payload() as usize;
        let bytes = &bytes[at..at + length];
        let bitmap = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let dense = link.tag() == 2;
        if bitmap == 0 || (!dense && bitmap.count_ones() as usize > SMALL_CAPACITY) {
            return Err(invalid("invalid node bitmap"));
        }
        Ok(MappedNode { bitmap, slots: &bytes[8..], width: self.slot_width(depth) as usize, dense })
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
        let (end, writes) = decode_log(&bytes, self.start, self.end, self.narrow, self.file_limit())?;
        self.apply(end, &writes)?;
        self.clear_log()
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
struct MappedNode<'a> {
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
    storage: &'a Storage,
    bytes: &'a [u8],
    order: Order,
    output: &'a mut [u64],
    count: usize,
}

impl<'a> Query<'a> {
    fn emit(&mut self, key: u64) {
        self.output[self.count] = key;
        self.count += 1;
    }

    fn node(&self, link: Link, depth: u32) -> io::Result<MappedNode<'a>> {
        self.storage.mapped_node(self.bytes, link, depth)
    }

    fn contains_child(&self, child: Link, depth: u32, suffix: u64) -> io::Result<bool> {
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

    fn nodes(&mut self, a: Link, b: Link, depth: u32, prefix: u64) -> io::Result<()> {
        let first = self.node(a, depth)?;
        let second;
        let other = if a == b {
            &first
        } else {
            second = self.node(b, depth)?;
            &second
        };
        let mut shared = first.bitmap & other.bitmap;
        while shared != 0 && self.count < self.output.len() {
            let branch = self.order.take(&mut shared);
            let prefix = prefix | ((branch as u64) << (58 - depth));
            let a_child = first.child(branch);
            let b_child = other.child(branch);
            let depth = depth + 6;
            validate_child(a_child, depth)?;
            validate_child(b_child, depth)?;
            match (a_child.tag(), b_child.tag()) {
                (0, _) => {
                    if self
                        .contains_child(b_child, depth, a_child.payload())?
                    {
                        self.emit(prefix | a_child.payload());
                    }
                }
                (_, 0) => {
                    if self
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
    storage: &'a Storage,
    bytes: &'a [u8],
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
                                    self.storage.mapped_node(self.bytes, link, depth + 6)?,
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
    fn narrow_redo_replays_adjacent_slots_after_a_mapped_query() -> io::Result<()> {
        let dir = TestDir::new();
        let mut index = Storage::create(&dir.0, 2)?;
        index.insert_batch([(0, 0), (0, 16), (1, 0), (1, 16)])?;
        let mut out = [0; 4];
        assert_eq!(index.intersection(0, 1, Order::Ascending, &mut out)?, 2);
        index.insert_batch([(0, 32), (1, 32)])?;
        assert_eq!(index.intersection(0, 1, Order::Ascending, &mut out)?, 3);
        let mut edit = Edit {
            storage: &index,
            writes: BTreeMap::new(),
            end: index.end,
        };
        edit.add(0, 48)?;
        edit.add(0, 64)?;
        edit.add(1, 48)?;
        edit.add(1, 64)?;
        let (end, writes) = (edit.end, edit.writes);
        assert!(writes.iter().any(|(&offset, word)| offset % 8 == 4 && word.width == 4));
        index.publish(end, &writes)?;
        drop(index);
        let index = Storage::open(&dir.0)?;
        assert_eq!(index.intersection(0, 1, Order::Descending, &mut out)?, 4);
        assert_eq!(out, [64, 48, 32, 16]);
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
