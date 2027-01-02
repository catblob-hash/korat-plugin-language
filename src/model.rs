//! What lies at a path: which model it is, by its own files or by its weights, in which form its weights lie, what goes with it.

use std::cell::OnceCell;
use std::rc::Rc;

use serde_json::{Value, json};

use crate::bare::{self, Bare};
use crate::config::Out;
use crate::disk::{Disk, join, name_of, parent};
use crate::folder::{self, beside, ggufs_beside, is_gguf, parts, weights_in};
use crate::gguf::{Gguf, ggml_type, gguf_format};
use crate::network::Config;
use crate::tensors::{Tensors, is_index, is_one};

/// NemoChonk Nano 95B: Mistral's own files, params.json and consolidated.safetensors, no config.json.
pub const CHONK: &str = "nemochonk";
/// Muse Glimmer 30B, 1.5 and the first one.
pub const MUSE: &str = "muse_glimmer";
/// The models there are (config.json `model_type`).
pub const TYPES: &[&str] = &["qwen3_5", "qwen3_5_moe", "qwen4_moe", "qwen4_exp", "qwen3_next", CHONK, MUSE];

/// llama.cpp's architectures of them, and the `model_type` each is. (qwen4exp: Qwen4 and Qwen3.8-Flash-Next.)
const ARCHS: &[(&str, &str)] = &[("qwen35", "qwen3_5"), ("qwen35moe", "qwen3_5_moe"), ("qwen4exp", "qwen4_moe"), ("qwen3next", "qwen3_next"), ("nemochonk", CHONK), ("muse-glimmer", MUSE)];

/// ggml types with one to two bits a weight as Bonsai's files have them: the engine multiplies with them as they are, and only so.
/// (Q2_0, 42, also stands among the types of other models' files: there it is one like the others.)
const LOW: &[u32] = &[41, 42, 142, 143];
const LOW_ARCHS: &[&str] = &["qwen35"];

/// Mistral's params.json in the words of a config.json, where it is one the engine runs in that form (None: another model's; their Hugging Face folders have a config.json).
pub fn of_params(p: &Value) -> Option<Value> {
    if !(p["hybrid_layer_pattern"].is_string() && p["gdp"].is_object()) {
        return None;
    }
    let vision = &p["vision_encoder"];
    let mut c = json!({
        "model_type": CHONK, "hidden_size": p["dim"], "num_hidden_layers": p["n_layers"], "vocab_size": p["vocab_size"], "max_position_embeddings": p["max_position_embeddings"],
        "num_experts": p["moe"]["num_experts"], "num_experts_per_tok": p["moe"]["num_experts_per_tok"], "num_nextn_predict_layers": p["mtp"]["n_layers"], "eos_token_id": 2,
    });
    if vision.is_object() {
        c["vision_config"] = vision.clone();
        for k in ["image_token_id", "image_break_token_id", "image_end_token_id"] {
            c[k] = vision[k].clone();
        }
    }
    Some(c)
}

pub struct Model<'a> {
    pub d: &'a Disk<'a>,
    /// The model itself: a folder, a file, the list of several, a GGUF file (of a split one its first part).
    pub path: String,
    /// its header, where it is one
    pub gguf: Option<Rc<Gguf>>,
    /// config.json, or what stands for it (null: a GGUF file)
    pub top: Value,
    /// known by its weights alone
    pub bare: Option<Bare>,
    /// `model_type`, "" where it has none
    pub kind: String,
    tensors: OnceCell<Option<Tensors>>,
}

/// Whether a file is a language model of llama.cpp's.
fn is_model(d: &Disk, p: &str) -> bool {
    is_gguf(p) && d.gguf(p).is_some_and(|g| g.is_llm())
}

/// The model a path means: a folder that holds one file means that, the weights inside a model's folder mean the folder.
fn meant(d: &Disk, asked: &str) -> String {
    if d.is_folder(asked) {
        if weights_in(d, asked).is_some() {
            return asked.to_owned();
        }
        // (an encoder of pictures, a next-token layer beside it is no model)
        let mut all: Vec<String> = d.files(asked).into_iter().filter(|p| is_gguf(p) && !name_of(p).starts_with("mtp-") && folder::part(p).is_none_or(|(n, _)| n == 1) && is_model(d, p)).collect();
        if all.len() == 1 {
            return all.remove(0);
        }
        return folder::only(d, asked).unwrap_or_else(|| asked.to_owned());
    }
    let up = parent(asked);
    if (is_one(asked) || is_index(asked)) && folder::header_at(d, up).as_deref() == Some(asked) && !at(d, up).kind.is_empty() {
        return up.to_owned();
    }
    asked.to_owned()
}

/// What a path means.
pub fn find<'a>(d: &'a Disk<'a>, asked: &str) -> Model<'a> {
    at(d, &meant(d, asked))
}

/// The model at a path itself.
pub fn at<'a>(d: &'a Disk<'a>, path: &str) -> Model<'a> {
    let mut m = Model { d, path: path.to_owned(), gguf: None, top: Value::Null, bare: None, kind: String::new(), tensors: OnceCell::new() };
    if is_gguf(path) {
        m.gguf = d.gguf(path).filter(|g| g.is_llm());
        let arch = m.gguf.as_ref().map(|g| g.str("general.architecture").to_owned()).unwrap_or_default();
        m.kind = ARCHS.iter().find(|a| a.0 == arch).map_or("", |a| a.1).to_owned();
        return m;
    }
    let is_folder = d.is_folder(path);
    let ours = |c: &Value| TYPES.contains(&c["model_type"].as_str().unwrap_or(""));
    if is_folder {
        if folder::only_holds(d, path) {
            return m;
        }
        let own = d.json(&join(path, "config.json")).or_else(|| of_params(&d.json(&join(path, "params.json"))?));
        if let Some(c) = own {
            m.top = c;
        }
    }
    // (a config.json that says another kind of model, or half of what there is: the weights know)
    if !ours(&m.top) {
        if let Some(t) = folder::header_at(d, path).and_then(|p| Tensors::read(d, &p)) {
            m.bare = bare::known(d, &t, d.json(&beside(d, path, "config.json")));
            let _ = m.tensors.set(Some(t));
        }
        if let Some(b) = &m.bare {
            m.top = b.config.clone();
        }
    }
    m.kind = m.top["model_type"].as_str().unwrap_or("").to_owned();
    m
}

impl Model<'_> {
    pub fn is_ours(&self) -> bool {
        TYPES.contains(&self.kind.as_str())
    }
    pub fn is_folder(&self) -> bool {
        self.d.is_folder(&self.path)
    }
    /// The text model's part of config.json.
    pub fn text(&self) -> &Value {
        crate::config::text_part(&self.top)
    }
    pub fn beside(&self, name: &str) -> String {
        beside(self.d, &self.path, name)
    }
    /// A small file beside it.
    pub fn json(&self, name: &str) -> Value {
        self.d.json(&self.beside(name)).unwrap_or(Value::Null)
    }
    /// What tensors it has (None: its files are not there, or cannot be read).
    pub fn tensors(&self) -> Option<&Tensors> {
        let at = || if self.is_folder() { weights_in(self.d, &self.path) } else { folder::header_at(self.d, &self.path) };
        self.tensors.get_or_init(|| Tensors::read(self.d, &at()?)).as_ref()
    }
    /// Whether a tensor has such a name: the list of several files says it without a look into them.
    fn named(&self, is: impl Fn(&str) -> bool) -> bool {
        let list = if self.is_folder() { weights_in(self.d, &self.path) } else { Some(self.path.clone()) }.filter(|p| is_index(p));
        match list.and_then(|p| self.d.index(&p)) {
            Some(i) => i.names.iter().any(|n| is(n)),
            None => self.tensors().is_some_and(|t| t.all.keys().any(|n| is(n))),
        }
    }
    fn names_end(&self, end: &str) -> bool {
        self.named(|n| n.ends_with(end))
    }
    /// The encoder of its pictures is among its own weights.
    pub fn has_eyes(&self) -> bool {
        match self.kind.as_str() {
            CHONK => self.names_end("patch_conv.weight"),
            MUSE => self.names_end("vision_tower.patch_embedder.patch_embedding.weight"),
            _ => self.named(|n| n.strip_prefix("model.").unwrap_or(n) == "visual.patch_embed.proj.weight"),
        }
    }

    pub fn experts(&self) -> bool {
        match &self.gguf {
            Some(g) => g.uint(&format!("{}.expert_count", g.str("general.architecture"))).unwrap_or(0) > 0,
            None => self.text()["num_experts"].as_f64().unwrap_or(0.0) >= 1.0,
        }
    }

    /// The longest sequence it takes, in tokens.
    pub fn context(&self) -> Option<u64> {
        let n = match &self.gguf {
            Some(g) => g.uint(&format!("{}.context_length", g.str("general.architecture"))),
            None => self.text()["max_position_embeddings"].as_f64().filter(|f| *f >= 0.0).map(|f| f as u64),
        };
        n.map(|n| n.clamp(64, 1 << 24))
    }

    pub fn hidden(&self) -> Option<u64> {
        match &self.gguf {
            Some(g) => g.hidden(),
            None => self.top["text_config"]["hidden_size"].as_u64().or_else(|| self.top["hidden_size"].as_u64()),
        }
    }

    /// Whether the weights have one to two bits and stay so.
    pub fn low(&self) -> bool {
        self.gguf.as_ref().is_some_and(|g| LOW_ARCHS.contains(&g.str("general.architecture")) && g.tensors.iter().any(|t| LOW.contains(&t.ty)))
    }

    /// The type most of the weights of its layers, or of its pictures' encoder, are stored in.
    pub fn stored(&self, visual: bool) -> Option<&'static str> {
        bare::stored(&self.tensors()?.all, visual)
    }

    /// The files its weights are in.
    pub fn files(&self) -> Vec<String> {
        if self.gguf.is_some() {
            return parts(&self.path);
        }
        let own = if self.is_folder() { weights_in(self.d, &self.path) } else { Some(self.path.clone()) };
        match own {
            Some(p) if is_index(&p) => crate::tensors::shards(self.d, &p).unwrap_or_default(),
            Some(p) => vec![p],
            None => Vec::new(),
        }
    }

    /// What it is, for people.
    pub fn about(&self) -> String {
        if let Some(g) = &self.gguf {
            return format!("{} · {}", self.kind, gguf_format(g));
        }
        if !self.is_folder() {
            return format!("{} · {}", self.kind, self.stored(false).unwrap_or_default());
        }
        // (a model with experts whose kind does not say so)
        let kind = if self.experts() && !self.kind.contains("moe") { format!("{} (moe)", self.kind) } else { self.kind.clone() };
        if self.d.is_file(&join(&self.path, "x16.json")) { format!("{kind} · korat-llm store") } else { kind }
    }

    // ------------------------------------------------------------------ the network

    pub fn network(&self) -> Out<Config> {
        let mut c = match &self.gguf {
            Some(_) => return crate::gguf_network(self.d, &self.path),
            None => match self.bare.as_ref().map(|b| b.params.as_ref().unwrap_or(&b.config)) {
                Some(j) => crate::config::load(j)?,
                // (NemoChonk's folder: `top` has a few numbers of params.json)
                None if self.kind == CHONK => crate::config::load(&self.d.json(&join(&self.path, "params.json")).ok_or("no params.json")?)?,
                None => crate::config::load(&self.top)?,
            },
        };
        let folder = if self.is_folder() { &self.path } else { parent(&self.path) };
        crate::looped::of(self.d, folder, &|n| self.named(|k| bare::PREFIXES.iter().any(|p| k.strip_prefix(p) == Some(n))), &mut c)?;
        Ok(c)
    }

    // ------------------------------------------------------------------ why it does not run

    /// None: nothing against it that can be seen in its files.
    pub fn refused(&self) -> Option<String> {
        if self.gguf.is_some() {
            return self.refused_gguf();
        }
        let is_folder = self.is_folder();
        if is_folder && drafter_folder(self.d, &self.path) {
            return Some("a block drafter (DFlash): guesses for a language model (`spec_file`), not a model by itself".into());
        }
        if let Some(b) = &self.bare {
            return b.lacks.clone();
        }
        if !self.is_ours() {
            let types = TYPES.join(", ");
            return Some(match self.kind.as_str() {
                "" => format!("not a model folder this server runs (a Hugging Face folder whose config.json model_type is one of {types})"),
                t => format!("model_type {t} is not one korat-llm runs ({types})"),
            });
        }
        if self.kind != CHONK {
            return None;
        }
        let missing = |f: &str| format!("{} is missing (an unfinished download?)", name_of(f));
        match weights_in(self.d, &self.path) {
            None => Some("it has no consolidated.safetensors (or consolidated.safetensors.index.json with its files)".into()),
            Some(_) => self.files().iter().find(|f| !self.d.is_file(f)).map(|f| missing(f)),
        }
    }

    fn refused_gguf(&self) -> Option<String> {
        let g = self.gguf.as_ref()?;
        let arch = g.str("general.architecture");
        if self.kind.is_empty() {
            return Some(format!("its architecture {arch} is not supported"));
        }
        for p in parts(&self.path) {
            let Some(h) = self.d.gguf(&p) else { return Some(format!("{} is missing (an unfinished download?)", name_of(&p))) };
            if let Some(t) = h.tensors.iter().find(|t| ggml_type(t.ty).is_none()) {
                return Some(format!("its weights of ggml type {} are not supported", t.ty));
            }
            if self.d.size(&p) < h.data_end() {
                return Some("the file is not complete (an unfinished download?)".into());
            }
        }
        if arch == "nemochonk" && g.tensor("blk.0.attn_norm.weight").is_none() {
            return Some("it is the next-token layer alone: put it beside the model's file".into());
        }
        if !LOW_ARCHS.contains(&arch) && g.tensors.iter().any(|t| t.ty != 42 && LOW.contains(&t.ty)) {
            return Some(format!("weights of one or two bits are not supported in the architecture {arch}"));
        }
        // (its n-gram table is a part of its own; some makers keep one file of it for all their sizes, to be named as the last part)
        if arch == "qwen4exp" && g.uint("qwen4exp.ple.ngram_size").is_some() && !parts(&self.path).iter().filter_map(|p| self.d.gguf(p)).any(|h| h.tensor("per_layer_token_embd.weight").is_some()) {
            return Some("its n-gram table (per_layer_token_embd) is missing".into());
        }
        crate::vocab::kind(g).err()
    }

    // ------------------------------------------------------------------ what goes with it

    /// The encoder of its pictures, where that is a GGUF file beside it.
    pub fn eyes(&self) -> Option<String> {
        let g = self.gguf.as_ref()?;
        match g.str("general.architecture") {
            "qwen35" | "qwen35moe" | "qwen4exp" => self.encoder(g),
            // (which of the two it is of is said there)
            "muse-glimmer" => self.encoder(g).filter(|p| self.d.gguf(p).is_some_and(|m| crate::sight::projector(&m).starts_with("muse-glimmer"))),
            // (16 bits before what was made of them)
            "nemochonk" => {
                let mut v: Vec<(u8, String)> = ggufs_beside(self.d, &self.path, "mmproj").into_iter().filter(|p| self.d.gguf(p).is_some_and(|m| m.str("general.architecture") == "clip" && m.str("clip.projector_type") == "pixtral")).map(|p| (if name_of(&p).contains("BF16") { 0 } else { u8::from(!name_of(&p).contains("16")) + 1 }, p)).collect();
                v.sort();
                v.into_iter().next().map(|x| x.1)
            }
            _ => None,
        }
    }

    /// llama.cpp's `mmproj` files of its width in its folder: the one whose name has the most of its own.
    fn encoder(&self, g: &Gguf) -> Option<String> {
        let hidden = g.hidden()?;
        let words = |p: &str| -> std::collections::HashSet<String> { crate::disk::stem(name_of(p)).to_lowercase().split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_owned).collect() };
        let mine = words(&self.path);
        let mut found: Vec<(usize, String)> = Vec::new();
        for p in self.d.files(parent(&self.path)) {
            if p == self.path || !p.ends_with(".gguf") || self.d.architecture(&p).as_deref() != Some("clip") {
                continue;
            }
            let Some(m) = self.d.gguf(&p) else { continue };
            if m.str("general.type") != "mmproj" || m.uint("clip.vision.projection_dim") != Some(hidden) {
                continue;
            }
            let deep = m.kv.get("clip.vision.is_deepstack_layers").and_then(Value::as_array).map(|a| a.iter().any(|x| x.as_bool() == Some(true)));
            found.push((if deep.is_none_or(|d| !d) { 1000 } else { 0 } + words(&p).intersection(&mine).count(), p));
        }
        found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        found.into_iter().next().map(|x| x.1)
    }

    /// How many tokens its next-token layer guesses ahead at most (0: it has none).
    pub fn guesses(&self) -> u32 {
        if self.kind == CHONK {
            let next = |g: &Gguf| g.tensors.iter().any(|t| t.name.ends_with(".nextn.eh_proj.weight"));
            let has = match &self.gguf {
                Some(g) => next(g) || ggufs_beside(self.d, &self.path, "mtp-").iter().filter_map(|p| self.d.gguf(p)).any(|g| g.str("general.architecture") == "nemochonk" && next(&g)),
                None => self.top["num_nextn_predict_layers"].as_u64() > Some(0),
            };
            return if has { 3 } else { 0 };
        }
        if self.kind == MUSE {
            return 0;
        }
        let layer = match &self.gguf {
            Some(g) => g.has_layer() || self.layer_beside(g),
            None => self.named(|n| n.starts_with("mtp.layers.")),
        };
        if layer { MOST_GUESSES } else { 0 }
    }

    /// The next-token layer beside a model that has none: `mtp-*.gguf` in its folder or in `MTP/` there, of the same architecture and width (korat-llm finds the same: engine llm/mtp.cpp).
    fn layer_beside(&self, g: &Gguf) -> bool {
        let like = |f: &str| name_of(f).starts_with("mtp-") && f.ends_with(".gguf") && self.d.gguf(f).is_some_and(|m| m.has_layer() && m.str("general.architecture") == g.str("general.architecture") && m.hidden() == g.hidden());
        let at = parent(&self.path);
        [at.to_owned(), join(at, "MTP")].iter().flat_map(|f| self.d.files(f)).any(|p| like(&p))
    }

    /// The DFlash 2 drafters for it: files and folders with `dflash` in their names, folders called `..-assistant`, made for a model as wide: in its own folder and in `MTP/` there (those korat-llm
    /// finds by itself, engine llm/dflash.cpp: first), the makers' repository beside it that has the folder's name with `-assistant` behind it (Muse Glimmer's), the others beside the folder. A width
    /// alone does not say for which model a drafter was made: the names tell the user. Each with the most tokens it guesses.
    pub fn drafters(&self) -> Vec<(String, u32)> {
        if self.kind == CHONK || !self.is_ours() {
            return Vec::new();
        }
        let (d, hidden) = (self.d, self.hidden());
        let own = if self.is_folder() { self.path.clone() } else { parent(&self.path).to_owned() };
        let fits = |p: &str, folder: bool| {
            let n = name_of(p).to_lowercase();
            (n.contains("dflash") || n.ends_with(ASSISTANT))
                && if folder {
                    width(d, p).is_some_and(|(c, h)| Some(h) == hidden && c["dflash_config"]["selector_rank"].as_u64().is_some_and(|r| r > 0))
                } else {
                    p.ends_with(".gguf") && d.gguf(p).is_some_and(|g| g.drafts_for(hidden))
                }
        };
        let mut out: Vec<String> = Vec::new();
        for f in [own.clone(), join(&own, "MTP"), parent(&own).to_owned()] {
            for e in d.list(&f).iter() {
                let p = join(&f, &e.name);
                if !out.contains(&p) && fits(&p, e.folder) {
                    out.push(p);
                }
            }
        }
        let twin = format!("{}{ASSISTANT}", name_of(&own));
        out.sort_by_key(|p| if p.starts_with(&format!("{own}/")) { 0 } else { u8::from(name_of(p) != twin) + 1 });
        let block = |p: &str| if d.is_folder(p) { width(d, p)?.0["dflash_config"]["block_size"].as_u64() } else { d.gguf(p)?.uint("dflash.block_size") };
        out.into_iter().map(|p| { let n = block(&p).map_or(MOST_GUESSES, |b| b.clamp(2, 64) as u32 - 1); (p, n) }).collect()
    }
}

/// Of a layer that is asked again and again, and of a drafter's block of eight.
const MOST_GUESSES: u32 = 7;
/// What Muse Glimmer's makers call a drafter's folder: the model's name with this behind it.
const ASSISTANT: &str = "-assistant";

/// The hidden size of a folder's language model (`text_config` or the file itself), and of a drafter's folder.
fn width(d: &Disk, folder: &str) -> Option<(Value, u64)> {
    let c = d.json(&join(folder, "config.json"))?;
    let h = c["text_config"]["hidden_size"].as_u64().or_else(|| c["hidden_size"].as_u64())?;
    Some((c, h))
}

/// Whether a folder is a block drafter's (its config.json has a `dflash_config`): no model by itself.
fn drafter_folder(d: &Disk, folder: &str) -> bool {
    width(d, folder).is_some_and(|(c, _)| c["dflash_config"].is_object())
}
