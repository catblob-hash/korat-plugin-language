//! A GGUF file's vocabulary as the tokenizer.json it stands for, and what ends a reply. The rules are llama.cpp's (src/llama-vocab.cpp: how each kind of vocabulary cuts a text, what is a special
//! token, what ends a generation).
//!
//! Two things are the model's makers' way and not llama.cpp's: a text of Qwen's is brought into Unicode's composed form
//! (NFC) first, as their tokenizer.json has it (a text that is in that form already gives the same tokens either way);
//! and `</s>` is HTML and ends nothing where the file has it as an ordinary token (llama.cpp ends Qwen's replies at it).

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Write;
use std::hash::{BuildHasher, Hasher};

use serde_json::{Value, json};

use crate::config::Out;
use crate::disk::Disk;
use crate::gguf::{Gguf, List, lists_of};

/// How a vocabulary cuts a text (tokenizer.ggml.pre): into bytes, by these expressions one after the other, then merged.
struct Pre {
    names: &'static [&'static str],
    cut: &'static [&'static str],
    /// a word that is a token is that token, whatever the merges make of it
    whole: bool,
    /// its text begins with bos_token where the file does not say
    bos: bool,
    nfc: bool,
}

const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)";
const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// (NemoChonk: digits by threes from a number's end)
const TEKKEN_NUM3: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const O200K: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// The pre-tokenizers by the names converters give them (llama-vocab.cpp `load`, `llama_vocab_get_bpe_pre`).
const PRES: &[Pre] = &[
    Pre { names: &["qwen2"], cut: &[QWEN2], whole: false, bos: false, nfc: true },
    Pre { names: &["qwen35"], cut: &[QWEN35], whole: false, bos: false, nfc: true },
    Pre { names: &["qwen4"], cut: &[QWEN35], whole: true, bos: false, nfc: false },
    Pre { names: &["tekken", "pixtral"], cut: &[TEKKEN], whole: true, bos: true, nfc: false },
    Pre { names: &["tekken-num3"], cut: &[TEKKEN_NUM3], whole: true, bos: true, nfc: false },
    // (Muse Glimmer: `inkling2` in its makers' files. Older ones say `llama4`, whose words are cut the same; its tokenizer.json takes a word that is a token whole)
    Pre { names: &["inkling2", "llama4"], cut: &[O200K], whole: true, bos: false, nfc: false },
    Pre { names: &["default", ""], cut: &[r"[\p{P}\$\+<=>\^~\|]+", GPT2, r"\p{N}+", r"[0-9][0-9][0-9]"], whole: false, bos: false, nfc: false },
];

fn pre(g: &Gguf) -> Out<&'static Pre> {
    let pre = g.str("tokenizer.ggml.pre");
    match g.str("tokenizer.ggml.model") {
        "gpt2" => PRES.iter().find(|p| p.names.contains(&pre)).ok_or_else(|| format!("its tokenizer of the kind {pre} is not supported")),
        "" => Err("it has no tokenizer (tokenizer.ggml.model)".into()),
        t => Err(format!("its tokenizer of the kind {t} is not supported")),
    }
}

/// Whether its kind is one there is a way for.
pub fn kind(g: &Gguf) -> Out<()> {
    pre(g).map(|_| ())
}

/// Tokens that end a generation wherever a vocabulary has them, by their text (llama-vocab.cpp `load`, special_eog_ids), and those
/// that fill in the middle of a text and end it too.
const ENDS: &[&str] = &["<|im_end|>", "<|endoftext|>", "</s>", "<|eot|>"];
const FILLS: &[(&str, &[&str])] = &[
    ("tokenizer.ggml.fim_pad_token_id", &["<|fim_pad|>"]),
    ("tokenizer.ggml.fim_rep_token_id", &["<|repo_name|>"]),
    ("tokenizer.ggml.fim_sep_token_id", &["<|file_sep|>"]),
];

/// What a chat needs of a GGUF file's vocabulary.
pub struct Vocab {
    /// tokenizer.json, as transformers would have written it, in ASCII
    pub tokenizer: String,
    /// the token every prompt begins with
    pub bos: Option<String>,
    pub ends: Vec<u32>,
}

// (types of tokens: tokenizer.ggml.token_type)
const UNKNOWN: i64 = 2;
const CONTROL: i64 = 3;
const OWN: i64 = 4;

/// `g`: the file's header without its long lists, which are read here as they lie: a quarter of a million words and twice as many merges.
pub fn read(d: &Disk, path: &str, g: &Gguf) -> Out<Vocab> {
    let pre = pre(g)?;
    let wanted = ["tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"];
    let mut lists = d.open(path).and_then(|f| lists_of(f, &wanted)).ok_or("not a readable GGUF file")?;
    let words = lists.remove(wanted[0]).filter(|l| l.kind == 8).ok_or("no tokenizer.ggml.tokens")?;
    let merges = lists.remove(wanted[2]).filter(|l| l.kind == 8).ok_or("no tokenizer.ggml.merges")?;
    let tokens: Vec<Cow<str>> = words.texts().enumerate().map(|(i, t)| if t.is_empty() { format!("[EMPTY_{i}]").into() } else { t }).collect();
    let mut ids: HashMap<&str, u32, Quick> = HashMap::with_capacity_and_hasher(tokens.len(), Quick::default());
    ids.extend(tokens.iter().enumerate().map(|(i, t)| (&**t, i as u32)));
    if ids.len() != tokens.len() {
        return Err("its vocabulary has a token twice".into());
    }
    let mut types: Vec<i64> = lists.remove(wanted[1]).map(|l| l.numbers()).unwrap_or_default();
    types.resize(tokens.len(), 1);

    // the special tokens: those the file names, those llama.cpp knows by their text
    let id = |k: &str| g.uint(k).map(|v| v as u32).filter(|i| (*i as usize) < tokens.len());
    let (bos, eos) = (id("tokenizer.ggml.bos_token_id"), id("tokenizer.ggml.eos_token_id"));
    let mut ends: Vec<u32> = Vec::new();
    let end = |i: u32, ends: &mut Vec<u32>| {
        if !ends.contains(&i) {
            ends.push(i);
        }
    };
    eos.into_iter().for_each(|i| end(i, &mut ends));
    for k in ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
        // (Muse Glimmer's <|eom|> ends one of a reply's messages, not the reply)
        if k.contains("eom") && g.str("general.architecture") == "muse-glimmer" {
            continue;
        }
        id(k).into_iter().for_each(|i| end(i, &mut ends));
    }
    for t in ENDS {
        if let Some(i) = ids.get(t).filter(|i| *t != "</s>" || types[**i as usize] == CONTROL || eos == Some(**i)) {
            end(*i, &mut ends);
            types[*i as usize] = CONTROL;
        }
    }
    for (k, texts) in FILLS {
        let named = id(k);
        if let Some(i) = named.or_else(|| texts.iter().find_map(|t| ids.get(t).copied())) {
            end(i, &mut ends);
            if named.is_none() {
                types[i as usize] = CONTROL;
            }
        }
    }
    let adds = g.kv.get("tokenizer.ggml.add_bos_token").and_then(Value::as_bool).unwrap_or(pre.bos);
    let tokenizer = tokenizer(g, pre, &tokens, &types, &merges, &ids);
    Ok(Vocab { tokenizer, bos: bos.filter(|_| adds).map(|i| tokens[i as usize].to_string()), ends })
}

/// tokenizer.json, as transformers would have written it for this vocabulary.
fn tokenizer(g: &Gguf, p: &Pre, tokens: &[Cow<str>], types: &[i64], merges: &List, ids: &HashMap<&str, u32, Quick>) -> String {
    let bytes = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
    let nfc = if p.nfc || g.kv.get("tokenizer.ggml.normalizer.nfc") == Some(&json!(true)) { json!({"type": "NFC"}) } else { Value::Null };
    let cuts: Vec<Value> = p.cut.iter().map(|r| json!({"type": "Split", "pattern": {"Regex": r}, "behavior": "Isolated", "invert": false})).chain([bytes.clone()]).collect();
    let added: Vec<Value> = tokens
        .iter()
        .enumerate()
        .filter(|(i, _)| matches!(types[*i], UNKNOWN | CONTROL | OWN))
        .map(|(i, t)| json!({"id": i, "content": t, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": types[i] != OWN}))
        .collect();
    let head = json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": nfc, "pre_tokenizer": {"type": "Sequence", "pretokenizers": cuts}, "post_processor": null, "decoder": bytes});
    let model = json!({"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": p.whole});
    // (the two long parts are written as they come, not kept as JSON first)
    let (head, model) = (crate::plain(&head), crate::plain(&model));
    let mut out = String::with_capacity(head.len() + model.len() + tokens.iter().map(|t| t.len() * 2 + 12).sum::<usize>() + merges.bytes.len() * 2 + merges.ends.len() * 8);
    out += &head[..head.len() - 1];
    out += ",\"model\":";
    out += &model[..model.len() - 1];
    out += ",\"vocab\":{";
    for (i, t) in tokens.iter().enumerate() {
        out.push_str(if i > 0 { ",\"" } else { "\"" });
        crate::ascii(t, &mut out);
        out += "\":";
        let _ = write!(out, "{i}");
    }
    out += "},\"merges\":[";
    let (mut joined, mut first) = (String::new(), true);
    for m in merges.texts() {
        let Some((l, r)) = m.split_once(' ') else { continue };
        joined.clear();
        joined += l;
        joined += r;
        if ids.contains_key(joined.as_str()) && ids.contains_key(l) && ids.contains_key(r) {
            out.push_str(if first { "[\"" } else { ",[\"" });
            crate::ascii(l, &mut out);
            out += "\",\"";
            crate::ascii(r, &mut out);
            out += "\"]";
            first = false;
        }
    }
    out += "]}}";
    out
}

/// A quick hash for words of a file that is read once (nobody gains by two of them meeting: a call is this file's alone).
#[derive(Default, Clone, Copy)]
struct Quick;
impl BuildHasher for Quick {
    type Hasher = Mix;
    fn build_hasher(&self) -> Mix {
        Mix(0)
    }
}
struct Mix(u64);
impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 29
    }
    fn write(&mut self, b: &[u8]) {
        for c in b.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.0 = (self.0.rotate_left(23) ^ u64::from_le_bytes(w) ^ (c.len() as u64) << 59).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
}
