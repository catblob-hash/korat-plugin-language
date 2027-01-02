//! Folders are read as they come: models of one file, of many and folders of models may lie side by side, each is one by itself. Files beside a model only override what is known of it, and
//! only where they can be nobody else's: `NAME.config.json`, `NAME.tokenizer.json`, `NAME.jinja` .. for `NAME.safetensors` (or .gguf), or by any name where the folder has one model.

use std::collections::HashSet;

use crate::disk::{Disk, has_ending, join, name_of, parent, stem};
use crate::tensors::{is_index, is_one, shards};

/// The names a folder's weights go by (transformers', Mistral's own), in one file or listed.
const WEIGHTS: [&str; 4] = ["model.safetensors", "model.safetensors.index.json", "consolidated.safetensors", "consolidated.safetensors.index.json"];

pub fn is_gguf(p: &str) -> bool {
    has_ending(p, "gguf")
}

/// `..-00002-of-00005.safetensors`: a part of a model in several files.
fn is_shard(p: &str) -> bool {
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    name_of(p).strip_suffix(".safetensors").and_then(|n| n.rsplit_once("-of-")).is_some_and(|(a, b)| digits(b) && a.rsplit_once('-').is_some_and(|(_, k)| digits(k)))
}

/// `..-00002-of-00003.gguf`: (2, 3), a part of a file that was split (gguf-split).
pub fn part(p: &str) -> Option<(u32, u32)> {
    let (head, of) = stem(name_of(p)).rsplit_once("-of-")?;
    let (_, no) = head.rsplit_once('-')?;
    let n = |s: &str| (s.len() == 5).then(|| s.parse::<u32>().ok()).flatten();
    Some((n(no)?, n(of)?))
}

/// The parts of a split file, by its first (one: the file).
pub fn parts(first: &str) -> Vec<String> {
    let Some((_, of)) = part(first) else { return vec![first.to_owned()] };
    let n = name_of(first);
    let head = &n[..n.len() - "00001-of-00001.gguf".len()];
    (1..=of.min(1000)).map(|k| join(parent(first), &format!("{head}{k:05}-of-{of:05}.gguf"))).collect()
}

/// The models whose files lie in a folder itself: a list of shards is one, a file that is no part of one another, a GGUF file (in parts: its first). What only goes with a model
/// (an encoder of pictures, a next-token layer, a drafter, an adapter) is none.
pub fn models_in(d: &Disk, folder: &str) -> Vec<String> {
    let all: Vec<String> = d.files(folder).into_iter().filter(|p| !name_of(p).starts_with('.')).collect();
    let lists: Vec<&String> = all.iter().filter(|p| is_index(p)).collect();
    let parts: HashSet<String> = lists.iter().flat_map(|l| shards(d, l).unwrap_or_default()).collect();
    let goes_with = |n: &str| n.starts_with("mtp-") || ["mmproj", "dflash", "adapter_model", "lora"].iter().any(|k| n.to_lowercase().contains(k));
    let mut v: Vec<String> = lists.into_iter().cloned().collect();
    v.extend(all.iter().filter(|p| !goes_with(name_of(p)) && (is_one(p) && !parts.contains(*p) && !is_shard(p) || is_gguf(p) && part(p).is_none_or(|(n, _)| n == 1))).cloned());
    v.sort();
    v
}

/// The weights that make a folder a model: by the usual names, else the one list of shards there. (One file under a name of its own is a model by itself, the folder only where it lies.)
pub fn weights_in(d: &Disk, folder: &str) -> Option<String> {
    WEIGHTS.iter().map(|w| join(folder, w)).find(|p| d.is_file(p)).or_else(|| {
        let mut v = models_in(d, folder);
        if v.len() == 1 && is_index(&v[0]) { v.pop() } else { None }
    })
}

/// Whether a folder is only where models lie, each a file of its own. A config.json among several is none of theirs.
pub fn only_holds(d: &Disk, folder: &str) -> bool {
    weights_in(d, folder).is_none() && !models_in(d, folder).is_empty()
}

/// The one model that lies in such a folder: what the folder's name means where a model is asked for.
pub fn only(d: &Disk, folder: &str) -> Option<String> {
    let mut v = if weights_in(d, folder).is_none() { models_in(d, folder) } else { Vec::new() };
    if v.len() == 1 { v.pop() } else { None }
}

/// The file whose header names a model's tensors: a safetensors file itself (or the list of several), a folder's.
pub fn header_at(d: &Disk, model: &str) -> Option<String> {
    if d.is_folder(model) {
        // (a folder without a config.json is a model by the usual names; any other file in it is one by itself)
        return if d.is_file(&join(model, "config.json")) { weights_in(d, model) } else { WEIGHTS.iter().map(|w| join(model, w)).find(|p| d.is_file(p)) };
    }
    (is_one(model) || is_index(model)).then(|| model.to_owned()).filter(|p| d.is_file(p))
}

/// A file that goes with a model, under the name a model folder has it by (it may not be there). For one file: `NAME.<name>` beside it, else the plain name where the folder has no other
/// model. A chat template may have any name that ends in .jinja.
pub fn beside(d: &Disk, model: &str, name: &str) -> String {
    let file = d.is_file(model);
    let folder = if file { parent(model) } else { model };
    let template = name == "chat_template.jinja";
    let mut own = Vec::new();
    if file {
        let n = name_of(model);
        let s = stem(n.strip_suffix(".index.json").unwrap_or(n));
        own.push(join(folder, &format!("{s}.{name}")));
        if template {
            own.push(join(folder, &format!("{s}.jinja")));
        }
    }
    if let Some(p) = own.iter().find(|p| d.is_file(p)) {
        return p.clone();
    }
    let plain = join(folder, name);
    let there = d.is_file(&plain);
    if there && !file || (there || template) && models_in(d, folder).len() == 1 {
        if there {
            return plain;
        }
        let mut all: Vec<String> = d.files(folder).into_iter().filter(|p| p.ends_with(".jinja") && !name_of(p).starts_with('.')).collect();
        if all.len() == 1 {
            return all.remove(0);
        }
    }
    own.into_iter().next().unwrap_or(plain)
}

/// The GGUF files beside a model's file whose names have `with` in them (a file in parts lies in a folder below the others; a next-token layer in a
/// folder `mtp`), as korat-llm looks for them.
pub fn ggufs_beside(d: &Disk, p: &str, with: &str) -> Vec<String> {
    let at = parent(p);
    for f in [at.to_owned(), parent(at).to_owned(), join(at, "mtp"), join(parent(at), "mtp")] {
        let v: Vec<String> = d.files(&f).into_iter().filter(|p| p.ends_with(".gguf") && name_of(p).contains(with)).collect();
        if !v.is_empty() {
            return v;
        }
    }
    Vec::new()
}
