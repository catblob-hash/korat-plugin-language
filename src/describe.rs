//! What the back end is told of a model (docs/plugins.md, "Language models"): one description, made of its files. Nothing of it is asked again while the model answers.

use serde_json::{Map, Value, json};

use crate::bare::PACKED;
use crate::config::Out;
use crate::disk::Disk;
use crate::model::{CHONK, MUSE, Model, find};

/// Every kernel that rounds otherwise than its baseline: the same formula on the same types; and its parts, as older clients name them. `moe-bf16` stores the experts' outputs in fewer bits.
fn speedups(m: &Model) -> &'static [&'static str] {
    match m.kind.as_str() {
        CHONK | MUSE => &["rounding"],
        k if k.contains("moe") || k == "qwen3_next" || k == "qwen4_exp" => &["moe-bf16", "rounding", "gdn-fp16", "gemm-split"],
        _ => &["rounding", "gdn-fp16", "gemm-split"],
    }
}

/// What its keys and values can be kept in, the default first: a NemoChonk's fp8, as its makers have it; those of Muse Glimmer's layers that see the whole context in bf16 or, as its makers
/// trained their INT4 and NVFP4 models, int4 or nvfp4; so can those of Qwen3.5, 3.6, 3.8 and Qwen3-Next, whose makers have no such form (Qwen4 reads a part of its context: a place, not a type).
fn kv(kind: &str) -> &'static [&'static str] {
    match kind {
        CHONK => &["fp8", "bf16"],
        k if k == MUSE || k.starts_with("qwen3_5") || k.starts_with("qwen3_next") => &["bf16", "int4", "nvfp4"],
        _ => &[],
    }
}

/// What a loader can say of it, what goes beside it.
fn takes(m: &Model, eyes: bool) -> Value {
    let mut t = json!({"experts": m.experts() || m.kind.contains("moe"), "lossy": speedups(m)});
    if !kv(&m.kind).is_empty() {
        t["kv"] = json!(kv(&m.kind));
    }
    if m.kind.starts_with("qwen4") {
        t["kv_places"] = json!(["vram", "ram"]);
    }
    if m.guesses() > 0 {
        t["guesses"] = json!(m.guesses());
    }
    if m.gguf.is_some() {
        // (its weights stay as they are unless a type is chosen; those of one or two bits always)
        t["weights"] = if m.low() { json!([]) } else { json!(["bf16", "fp16", "int8", "fp8", "int4"]) };
        t["activations"] = json!(["bf16", "int8"]);
        return t;
    }
    // (activations chosen alone go with these)
    let mut stored = Map::new();
    stored.extend(m.stored(false).map(|s| ("layers".to_owned(), json!(s))));
    if eyes {
        stored.extend(m.stored(true).map(|s| ("sight".to_owned(), json!(s))));
    }
    // (Muse Glimmer's INT4 weights run as its makers train and run them, layers and head with 8-bit activations)
    if m.kind == MUSE && stored.get("layers").is_some_and(|s| s == PACKED) {
        t["as_made"] = json!([["--dense", "file/i8"], ["--head", "file/i8"]]);
    }
    t["stored"] = Value::Object(stored);
    t
}

/// `asked`: a path among the model folders. `whole`: as it is opened, with the tokenizer of a file that has only a vocabulary (the second one given); else a first look, for a list. An empty
/// object: none of this plugin's.
pub fn describe(d: &Disk, asked: &str, whole: bool) -> Out<(Value, Option<String>)> {
    let m = find(d, asked);
    if m.kind.is_empty() && m.gguf.is_none() && !d.is_folder(&m.path) {
        return Ok((json!({}), None));
    }
    let mut v = json!({"model": m.path});
    let refused = m.refused();
    if !m.is_ours() {
        // (a folder of something else says why only where somebody asks for that very folder)
        v["refused"] = json!(refused);
        return Ok((v, None));
    }
    v["kind"] = json!(m.kind);
    v["about"] = json!(m.about());
    if let Some(n) = m.context() {
        v["context"] = json!(n);
    }
    let mut files = json!({"weights": m.files()});
    let eyes = m.eyes();
    if let Some(why) = refused {
        v["refused"] = json!(why);
        v["files"] = files;
        return Ok((v, None));
    }
    let mut no = |e: String| v["refused"] = json!(e);
    let sight = crate::sight::of(&m, eyes.as_deref()).unwrap_or_else(|e| { no(e); None });
    let words = crate::words::of(&m).unwrap_or_else(|e| { no(e); Value::Null });
    match m.network() {
        Ok(c) => v["network"] = c.says(),
        Err(e) => no(e),
    }
    let guesses: Vec<Value> = m.drafters().into_iter().map(|(p, n)| json!({"file": p, "most": n})).collect();
    if !guesses.is_empty() {
        files["guesses"] = json!(guesses);
    }
    if sight.is_some() && eyes.is_some() {
        files["sight"] = json!(eyes);
    }
    v["takes"] = takes(&m, sight.is_some());
    v["files"] = files;
    if let Some(s) = sight {
        v["sight"] = s;
    }
    v["words"] = words;
    let tokenizer = if whole && v["refused"].is_null() { crate::words::opened(&m, &mut v["words"])? } else { None };
    Ok((v, tokenizer))
}
