//! How a model is spoken to: its tokenizer, its chat template, what ends a reply, the sampling its makers name.

use serde_json::{Map, Value, json};

use crate::bare::{MUSE_ROWS, QWEN35};
use crate::config::Out;
use crate::disk::{Disk, has_ending, join, name_of, stem};
use crate::gguf::Gguf;
use crate::model::{CHONK, MUSE, Model};
use crate::vocab;

/// Qwen3.5's format, as its first models have it, and Qwen4's: written so that a conversation keeps its earlier tokens (`keep`: where a prompt is worth keeping).
const FORMAT35: &str = include_str!("qwen35.jinja");
const FORMAT4: &str = include_str!("qwen4.jinja");
/// Of a Qwen3-Next that is its weights alone: how all of Qwen's speak, and no more (its own template beside it has the functions).
const CHATML: &str = "{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}";
/// NemoChonk's: its makers' folder has none (mistral-common writes its prompts); llama.cpp's template for it, which says the same.
const NEMOCHONK: &str = include_str!("nemochonk.jinja");
/// Muse Glimmer 1.5's, as its makers publish it (meta-models/Muse-Glimmer-1.5-30B, Apache-2.0): for its weights alone.
const MUSES: &str = include_str!("muse.jinja");

/// Qwen's models whose cards name a sampling for thinking and one without. (The Next models of before have one, in generation_config.json.)
fn carded(kind: &str) -> bool {
    kind.starts_with("qwen3_5") || kind.starts_with("qwen4")
}

// ------------------------------------------------------------------ the tokenizer

/// Where a model's tokenizer comes from: {"file", "form"} beside it, or {"data", "set"}: one Korat ships, with what is other in this model's. {"lacks"}: why there is none (one can be named).
pub fn tokenizer(m: &Model) -> Value {
    found(m).unwrap_or_else(|why| json!({"lacks": why}))
}

fn found(m: &Model) -> Out<Value> {
    let d = m.d;
    let file = |p: String, form: &str| Ok(json!({"file": p, "form": form}));
    if m.is_folder() {
        let own = [("tokenizer-compat/tokenizer.json", "tokenizer"), ("tokenizer.json", "tokenizer"), ("vocab.json", "vocab")];
        if let Some((n, form)) = own.iter().find(|(n, _)| d.is_file(&join(&m.path, n))) {
            return file(join(&m.path, n), form);
        }
    }
    let own = m.beside("tokenizer.json");
    if d.is_file(&own) {
        return file(own, "tokenizer");
    }
    if m.kind == CHONK {
        let own = m.beside("tekken.json");
        // (its makers' licence does not go with this program's: the one file Korat cannot bring along)
        return if d.is_file(&own) { file(own, "tekken") } else if m.is_folder() { Err("it has no tekken.json (its tokenizer, beside params.json)".into()) } else { Err(format!("its tokenizer is not among those Korat may ship: put the makers' tekken.json beside it, named {}", name_of(&own))) };
    }
    let rows = m.top["text_config"]["vocab_size"].as_u64().or(m.top["vocab_size"].as_u64()).unwrap_or(0);
    // Qwen3.5's words serve three ways of cutting a text: the file Korat has is MOSS-Image's (letters without their marks); the language models take the marks along; Qwen4 does too, brings
    // nothing into the composed form and knows a word that is a token before it merges one. (As Qwen3.5-9B's and Qwen4-35B-A3B's own files have it.)
    let bytes = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
    let mut set = Map::new();
    let data = match rows {
        // (tables have rows behind the last token: Qwen3.5's 248320, Qwen3's 151936; some who merge models cut or add a few)
        QWEN35..=248600 => {
            set.insert("pre_tokenizer".into(), json!({"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": vocab::QWEN35}, "behavior": "Isolated", "invert": false}, bytes]}));
            set.insert("decoder".into(), bytes);
            if m.kind == "qwen4_moe" {
                set.insert("normalizer".into(), Value::Null);
                set.insert("model".into(), json!({"ignore_merges": true}));
            }
            "qwen35_tokenizer.json"
        }
        151669..=152100 => "qwen3vl_tokenizer.json",
        n if n == MUSE_ROWS && m.kind == MUSE => "muse_tokenizer.json",
        _ => return Err(format!("its vocabulary of {rows} is none of those Korat has: put its tokenizer.json beside it, named {}", name_of(&own))),
    };
    Ok(json!({"data": data, "set": set}))
}

// ------------------------------------------------------------------ the template

type Named = Vec<(String, String)>;

/// The templates of a model by name, as transformers finds them: chat_template.jinja with
/// additional_chat_templates/*.jinja, else tokenizer_config.json's `chat_template` (one, or a list of named ones);
/// else a processor's chat_template.json. Empty: it has none.
fn sources(m: &Model) -> Named {
    let d = m.d;
    let mut v: Named = Vec::new();
    if let Some(t) = d.text(&m.beside("chat_template.jinja")) {
        v.push(("default".to_owned(), t));
    }
    for p in d.files(&join(&m.path, "additional_chat_templates")).into_iter().filter(|p| has_ending(p, "jinja")) {
        if let Some(t) = d.text(&p) {
            v.push((stem(name_of(&p)).to_owned(), t));
        }
    }
    for f in ["tokenizer_config.json", "chat_template.json"] {
        if !v.is_empty() {
            break;
        }
        match m.json(f).get_mut("chat_template").map(Value::take) {
            Some(Value::String(s)) => v.push(("default".to_owned(), s)),
            Some(Value::Array(a)) => v.extend(a.iter().filter_map(|t| Some((t["name"].as_str()?.to_owned(), t["template"].as_str()?.to_owned())))),
            Some(Value::Object(o)) => v.extend(o.iter().filter_map(|(k, t)| Some((k.clone(), t.as_str()?.to_owned())))),
            _ => {}
        }
    }
    if v.is_empty() {
        let own = match m.kind.as_str() {
            CHONK => Some(NEMOCHONK),
            MUSE => Some(MUSES),
            "qwen3_next" if m.bare.is_some() && !d.is_file(&join(&m.path, "config.json")) => Some(CHATML),
            _ => None,
        };
        v.extend(own.map(|t| ("default".to_owned(), t.to_owned())));
    }
    // (a lone template is the default, whatever it is called)
    if v.len() == 1 {
        v[0].0 = "default".to_owned();
    }
    v
}

/// The format of a family written out here, for those of its models whose own template says no more. (Qwen3.6 keeps earlier thinking where it is told to, Qwen3.8 always, and has three efforts:
/// their templates say so.)
fn format(m: &Model, own: &Named) -> Option<&'static str> {
    let kind = m.kind.as_str();
    if kind.starts_with("qwen4") && kind != "qwen4_exp" {
        return Some(FORMAT4);
    }
    let says = |n: &str| own.iter().any(|(_, t)| t.contains(n));
    if kind.starts_with("qwen3_5") {
        return (!says("preserve_thinking") && !says("reasoning_effort")).then_some(FORMAT35);
    }
    // (Qwen3.8-Flash-Next that is its weights alone: as those it comes after speak)
    (kind == "qwen4_exp" && m.bare.is_some() && !m.d.is_file(&m.beside("chat_template.jinja"))).then_some(FORMAT35)
}

/// The tokenizer's named special tokens (bos_token, eos_token, ...): tokenizer_config.json's, else
/// special_tokens_map.json's.
fn specials(m: &Model) -> Map<String, Value> {
    let (config, map) = (m.json("tokenizer_config.json"), m.json("special_tokens_map.json"));
    let text = |v: &Value| v.as_str().or_else(|| v["content"].as_str()).map(str::to_owned);
    if config.is_null() && map.is_null() {
        let own = |b: &str, e: &str| [("bos_token", b), ("eos_token", e)].map(|(k, v)| (k.to_owned(), json!(v))).into_iter().collect();
        match m.kind.as_str() {
            CHONK => return own("<s>", "</s>"),
            MUSE => return own("<|begin_of_text|>", "<|end_of_text|>"),
            _ => {}
        }
    }
    ["bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token"].iter().filter_map(|k| {
        let own = config.get(*k);
        Some(((*k).to_owned(), json!(own.map(text).unwrap_or_else(|| text(&map[*k]))?)))
    }).collect()
}

fn named(t: Named) -> Value {
    Value::Object(t.into_iter().map(|(k, v)| (k, Value::String(v))).collect())
}

// ------------------------------------------------------------------ sampling

/// Qwen3.5's and Qwen4's model cards.
fn cards() -> Value {
    json!({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5, "thinking": {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0}})
}

/// generation_config.json's values (null: there is none), and what a model's card says where that says nothing. What is left out is vLLM's own (vllm/config/model.py `get_diff_sampling_param`).
fn sampling(g: &Value, kind: &str) -> Value {
    let mut s = Map::new();
    if let Some(n) = g["max_new_tokens"].as_u64() {
        s.insert("max_tokens".into(), json!(n));
    }
    for k in ["temperature", "top_p", "min_p", "presence_penalty", "repetition_penalty"] {
        if let Some(x) = g[k].as_f64() {
            s.insert(k.into(), json!(x));
        }
    }
    // (-1, vLLM's word for all)
    if let Some(n) = g["top_k"].as_i64() {
        s.insert("top_k".into(), json!(n.max(0)));
    }
    let card: &[(&str, Value)] = match kind {
        MUSE => &[("top_p", json!(0.95)), ("top_k", json!(64))],
        CHONK => &[("min_p", json!(0.005))],
        _ => &[],
    };
    for (k, v) in card {
        s.entry(*k).or_insert(v.clone());
    }
    Value::Object(s)
}

// ------------------------------------------------------------------ all of it

/// Everything but a GGUF file's tokenizer, which only [`opened`] makes.
pub fn of(m: &Model) -> Out<Value> {
    if let Some(g) = &m.gguf {
        return of_gguf(m, g);
    }
    let own = sources(m);
    if let Some(t) = format(m, &own) {
        return Ok(json!({"tokenizer": tokenizer(m), "templates": {"default": t}, "ends": ["<|im_end|>", "<|endoftext|>"], "sampling": cards()}));
    }
    let specials = specials(m);
    // what ends a reply: as vLLM has it (generation_config.json, config.json, the tokenizer's eos_token); the token a template puts behind one is found by trying it
    let generation = m.json("generation_config.json");
    let mut ends: Vec<Value> = Vec::new();
    for v in [&generation["eos_token_id"], &m.text()["eos_token_id"], &m.top["eos_token_id"]] {
        let ids = match v {
            Value::Array(a) => a.iter().filter_map(Value::as_u64).collect(),
            v => v.as_u64().into_iter().collect::<Vec<_>>(),
        };
        ends.extend(ids.into_iter().map(|i| json!(i)));
    }
    ends.extend(specials.get("eos_token").cloned());
    let mut w = json!({"tokenizer": tokenizer(m), "templates": named(own), "ends": ends, "sampling": if carded(&m.kind) { cards() } else { sampling(&generation, &m.kind) }});
    // (whether a text gets its bos_token: the tokenizer's file says, tokenizer_config.json goes before it, but a class without a say of its own does as its file has it, whatever the configuration says)
    if let Some(b) = specials.get("bos_token") {
        let config = m.json("tokenizer_config.json");
        w["bos"] = b.clone();
        if let Some(yes) = config["add_bos_token"].as_bool().filter(|yes| *yes || !matches!(config["tokenizer_class"].as_str(), Some("PreTrainedTokenizerFast" | "TokenizersBackend"))) {
            w["bos_added"] = json!(yes);
        }
    }
    w["specials"] = Value::Object(specials);
    Ok(w)
}

/// The templates by name ("default", "tool_use": `tokenizer.chat_template`, and named ones), and bos_token, eos_token, .. as they read them.
fn chat(d: &Disk, path: &str, g: &Gguf) -> (Named, Map<String, Value>) {
    let mut t: Named = Vec::new();
    if let Some(x) = g.kv.get("tokenizer.chat_template").and_then(Value::as_str) {
        t.push(("default".into(), x.into()));
    }
    for n in g.kv.get("tokenizer.chat_templates").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str) {
        if let Some(x) = g.kv.get(&format!("tokenizer.chat_template.{n}")).and_then(Value::as_str).filter(|_| n != "default") {
            t.push((n.into(), x.into()));
        }
    }
    if t.len() == 1 {
        t[0].0 = "default".into();
    }
    let of = [("bos_token", "bos"), ("eos_token", "eos"), ("unk_token", "unknown"), ("pad_token", "padding"), ("sep_token", "seperator"), ("mask_token", "mask")];
    let ids: Vec<(&str, u64)> = of.iter().filter_map(|(k, n)| Some((*k, g.uint(&format!("tokenizer.ggml.{n}_token_id"))?))).collect();
    let texts = d.open(path).map(|f| crate::gguf::texts_of(f, "tokenizer.ggml.tokens", &ids.iter().map(|x| x.1).collect::<Vec<_>>())).unwrap_or_default();
    (t, ids.iter().filter_map(|(k, i)| Some(((*k).to_owned(), json!(texts.get(i)?)))).collect())
}

fn of_gguf(m: &Model, g: &Gguf) -> Out<Value> {
    let (mut t, specials) = chat(m.d, &m.path, g);
    // (one that lies beside the file goes before its own)
    if let Some(x) = m.d.text(&m.beside("chat_template.jinja")) {
        t = vec![("default".to_owned(), x)];
    }
    if t.is_empty() && m.kind == MUSE {
        t.push(("default".to_owned(), MUSES.to_owned()));
    }
    let mut w = json!({"tokenizer": {"made": true}, "templates": named(t), "specials": specials, "ends": []});
    // `general.sampling.*`; what Qwen's model cards say holds for their GGUF files too
    let own: Map<String, Value> = [("temp", "temperature"), ("top_k", "top_k"), ("top_p", "top_p"), ("min_p", "min_p"), ("penalty_repeat", "repetition_penalty")].iter()
        .filter_map(|(k, to)| Some(((*to).to_owned(), json!(g.kv.get(&format!("general.sampling.{k}")).and_then(Value::as_f64)?)))).collect();
    w["sampling"] = if !own.is_empty() { Value::Object(own) } else if carded(&m.kind) { cards() } else { sampling(&Value::Null, &m.kind) };
    Ok(w)
}

/// ... and the tokenizer of a GGUF file, made of its vocabulary, with what follows from that.
pub fn opened(m: &Model, w: &mut Value) -> Out<Option<String>> {
    let Some(g) = &m.gguf else { return Ok(None) };
    let v = vocab::read(m.d, &m.path, g)?;
    w["ends"] = json!(v.ends);
    if let Some(b) = v.bos {
        // (llama.cpp puts it in front of a conversation's prompt too, where the template does not)
        (w["bos"], w["bos_added"], w["bos_first"]) = (json!(b), json!(true), json!(true));
    }
    Ok(Some(v.tokenizer))
}
