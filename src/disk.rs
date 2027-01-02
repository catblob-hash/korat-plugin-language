//! The folders a model lies in, as this plugin sees them: names with `/` between them, each folder listed once a call.

use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::rc::Rc;

use serde_json::Value;

use crate::gguf::{Gguf, read_gguf};
use crate::tensors::Index;

pub trait File: Read + Seek {
    fn size(&self) -> u64;
}
impl File for korat_plugin::Reader {
    fn size(&self) -> u64 {
        korat_plugin::Reader::size(self)
    }
}

/// What lies in a folder: a file and its size, or a folder.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub name: String,
    pub size: u64,
    pub folder: bool,
}

/// Where the files come from: the sandbox, or (tests, examples) a drive.
pub trait Source {
    fn open(&self, path: &str) -> Option<Box<dyn File>>;
    fn list(&self, folder: &str) -> Vec<Entry>;
}

impl Source for korat_plugin::Call {
    fn open(&self, path: &str) -> Option<Box<dyn File>> {
        korat_plugin::Call::open(self, path).ok().map(|f| Box::new(f) as _)
    }
    fn list(&self, folder: &str) -> Vec<Entry> {
        let one = |l: korat_plugin::Listed| match l.name.strip_suffix('/') {
            Some(n) => Entry { name: n.to_owned(), size: 0, folder: true },
            None => Entry { name: l.name, size: l.size, folder: false },
        };
        korat_plugin::Call::list(self, folder).unwrap_or_default().into_iter().map(one).collect()
    }
}

pub struct Disk<'a> {
    from: &'a dyn Source,
    lists: RefCell<HashMap<String, Rc<Vec<Entry>>>>,
    ggufs: RefCell<HashMap<String, Option<Rc<Gguf>>>>,
    indexes: RefCell<HashMap<String, Option<Rc<Index>>>>,
}

pub fn name_of(path: &str) -> &str {
    path.rsplit_once('/').map_or(path, |p| p.1)
}
pub fn parent(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |p| p.0)
}
pub fn join(folder: &str, name: &str) -> String {
    if folder.is_empty() { name.to_owned() } else { format!("{folder}/{name}") }
}
/// A name without its last ending.
pub fn stem(name: &str) -> &str {
    name.rsplit_once('.').map_or(name, |s| s.0)
}
pub fn has_ending(path: &str, ending: &str) -> bool {
    name_of(path).rsplit_once('.').is_some_and(|(s, e)| !s.is_empty() && e.eq_ignore_ascii_case(ending))
}

/// The largest small file (a tokenizer.json of 262 144 words has 30 MB).
const SMALL: u64 = 256 << 20;

impl<'a> Disk<'a> {
    pub fn new(from: &'a dyn Source) -> Self {
        Disk { from, lists: Default::default(), ggufs: Default::default(), indexes: Default::default() }
    }
    /// By name.
    pub fn list(&self, folder: &str) -> Rc<Vec<Entry>> {
        if let Some(l) = self.lists.borrow().get(folder) {
            return l.clone();
        }
        let mut l = self.from.list(folder);
        l.sort_by(|a, b| a.name.cmp(&b.name));
        let l = Rc::new(l);
        self.lists.borrow_mut().insert(folder.to_owned(), l.clone());
        l
    }
    /// The files of a folder, by their paths.
    pub fn files(&self, folder: &str) -> Vec<String> {
        self.list(folder).iter().filter(|e| !e.folder).map(|e| join(folder, &e.name)).collect()
    }
    fn entry(&self, path: &str) -> Option<Entry> {
        let l = self.list(parent(path));
        l.binary_search_by(|e| e.name.as_str().cmp(name_of(path))).ok().map(|i| l[i].clone())
    }
    pub fn is_file(&self, path: &str) -> bool {
        self.entry(path).is_some_and(|e| !e.folder)
    }
    pub fn is_folder(&self, path: &str) -> bool {
        self.entry(path).is_some_and(|e| e.folder)
    }
    pub fn size(&self, path: &str) -> u64 {
        self.entry(path).map_or(0, |e| e.size)
    }
    pub fn open(&self, path: &str) -> Option<Box<dyn File>> {
        if !self.is_file(path) { None } else { self.from.open(path) }
    }
    pub fn bytes(&self, path: &str) -> Option<Vec<u8>> {
        let mut f = self.open(path)?;
        if f.size() > SMALL {
            return None;
        }
        let mut b = vec![0u8; f.size() as usize];
        f.read_exact(&mut b).ok()?;
        Some(b)
    }
    pub fn text(&self, path: &str) -> Option<String> {
        String::from_utf8(self.bytes(path)?).ok()
    }
    /// An object.
    pub fn json(&self, path: &str) -> Option<Value> {
        serde_json::from_slice(&self.bytes(path)?).ok().filter(Value::is_object)
    }
    /// A list of a model's files.
    pub fn index(&self, path: &str) -> Option<Rc<Index>> {
        if let Some(i) = self.indexes.borrow().get(path) {
            return i.clone();
        }
        let i = self.bytes(path).and_then(|b| Index::read(&b)).map(Rc::new);
        self.indexes.borrow_mut().insert(path.to_owned(), i.clone());
        i
    }
    /// So many bytes from there on.
    pub fn piece(&self, path: &str, at: u64, len: u64) -> Option<Vec<u8>> {
        let mut f = self.open(path)?;
        if len > SMALL || at.checked_add(len)? > f.size() {
            return None;
        }
        f.seek(SeekFrom::Start(at)).ok()?;
        let mut b = vec![0u8; len as usize];
        f.read_exact(&mut b).ok()?;
        Some(b)
    }
    /// A GGUF file's header, without its long lists.
    pub fn gguf(&self, path: &str) -> Option<Rc<Gguf>> {
        if let Some(g) = self.ggufs.borrow().get(path) {
            return g.clone();
        }
        let g = self.gguf_with(path, &[]).map(Rc::new);
        self.ggufs.borrow_mut().insert(path.to_owned(), g.clone());
        g
    }
    /// ... with these lists.
    pub fn gguf_with(&self, path: &str, want: &[&str]) -> Option<Gguf> {
        let f = self.open(path)?;
        let len = f.size();
        read_gguf(f, len, want)
    }
    /// The first text a GGUF file's metadata say, which is its architecture: enough to pass over the many that are no encoder.
    pub fn architecture(&self, path: &str) -> Option<String> {
        if let Some(Some(g)) = self.ggufs.borrow().get(path) {
            return Some(g.str("general.architecture").to_owned());
        }
        crate::gguf::architecture(self.open(path)?)
    }
}

/// A drive's own folders (tests, examples), beneath `root`.
#[cfg(not(target_arch = "wasm32"))]
pub struct Drive(pub std::path::PathBuf);
#[cfg(not(target_arch = "wasm32"))]
impl File for std::fs::File {
    fn size(&self) -> u64 {
        self.metadata().map_or(0, |m| m.len())
    }
}
#[cfg(not(target_arch = "wasm32"))]
impl Source for Drive {
    fn open(&self, path: &str) -> Option<Box<dyn File>> {
        std::fs::File::open(self.0.join(path)).ok().map(|f| Box::new(f) as _)
    }
    fn list(&self, folder: &str) -> Vec<Entry> {
        let one = |e: std::fs::DirEntry| {
            let m = std::fs::metadata(e.path()).ok()?;
            Some(Entry { name: e.file_name().to_str()?.to_owned(), size: if m.is_dir() { 0 } else { m.len() }, folder: m.is_dir() })
        };
        std::fs::read_dir(self.0.join(folder)).into_iter().flatten().flatten().filter_map(one).collect()
    }
}
