//! The headers of safetensors files: what tensors a model has, of which types and shapes, in one file or many.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::Read;

use serde::Deserialize;

use crate::disk::{Disk, join, name_of, parent};

#[derive(Clone, Debug, Deserialize)]
pub struct Tensor {
    #[serde(default)]
    pub dtype: String,
    #[serde(default)]
    pub shape: Vec<u64>,
    #[serde(default)]
    data_offsets: Vec<u64>,
    /// The file it is in, and where that one's data begins.
    #[serde(skip)]
    of: usize,
}

#[derive(Default)]
pub struct Tensors {
    pub all: HashMap<String, Tensor>,
    files: Vec<(String, u64)>,
}

/// A path that ends in .safetensors.
pub fn is_one(p: &str) -> bool {
    crate::disk::has_ending(p, "safetensors")
}
/// The list of a model's files, where its weights are in several.
pub fn is_index(p: &str) -> bool {
    name_of(p).ends_with(".safetensors.index.json")
}

/// A list of a model's files: its tensors' names, and the files, sorted, each once.
#[derive(Default)]
pub struct Index {
    pub names: Vec<Box<str>>,
    files: Vec<String>,
}

/// (100 000 tensors in 7 MB: read as names and files at once, not as JSON of any kind)
#[derive(Deserialize)]
struct Map<'a> {
    #[serde(borrow)]
    weight_map: HashMap<Cow<'a, str>, Cow<'a, str>>,
}

impl Index {
    pub fn read(b: &[u8]) -> Option<Index> {
        let Map { weight_map } = serde_json::from_slice(b).ok()?;
        let mut files: Vec<String> = weight_map.values().map(|f| &**f).collect::<HashSet<_>>().into_iter().map(str::to_owned).collect();
        files.sort();
        Some(Index { names: weight_map.keys().map(|k| (&**k).into()).collect(), files })
    }
}

/// The files a list names (in its folder).
pub fn shards(d: &Disk, index: &str) -> Option<Vec<String>> {
    Some(d.index(index)?.files.iter().map(|f| join(parent(index), f)).collect())
}

impl Tensors {
    /// Of a file, or of all those of a list that are there.
    pub fn read(d: &Disk, path: &str) -> Option<Tensors> {
        let mut t = Tensors::default();
        if !is_index(path) {
            return t.add(d, path).map(|()| t);
        }
        for f in shards(d, path)?.iter().filter(|f| d.is_file(f)) {
            t.add(d, f)?;
        }
        (!t.files.is_empty()).then_some(t)
    }

    fn add(&mut self, d: &Disk, path: &str) -> Option<()> {
        let mut f = d.open(path)?;
        let mut n = [0u8; 8];
        f.read_exact(&mut n).ok()?;
        let n = u64::from_le_bytes(n);
        if n > 64 << 20 || n > f.size() {
            return None;
        }
        let mut b = vec![0u8; n as usize];
        f.read_exact(&mut b).ok()?;
        let mut own: HashMap<String, Tensor> = serde_json::from_slice(&b).ok()?;
        own.remove("__metadata__");
        let of = self.files.len();
        own.values_mut().for_each(|t| t.of = of);
        self.files.push((path.to_owned(), 8 + n));
        if self.all.is_empty() { self.all = own } else { self.all.extend(own) }
        Some(())
    }

    pub fn has(&self, k: &str) -> bool {
        self.all.contains_key(k)
    }
    pub fn shape(&self, k: &str) -> Option<&[u64]> {
        self.all.get(k).map(|t| &t.shape[..])
    }
    /// The bytes of a small one.
    pub fn bytes(&self, d: &Disk, k: &str) -> Option<Vec<u8>> {
        let t = self.all.get(k)?;
        let [a, b] = t.data_offsets[..] else { return None };
        let (file, at) = &self.files[t.of];
        d.piece(file, at.checked_add(a)?, b.checked_sub(a).filter(|n| *n <= 1 << 20)?)
    }
}
