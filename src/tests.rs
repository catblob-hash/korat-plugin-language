//! Against what the engine's own readers make of published files (testdata/networks.json: `korat-llm network`, their weights left out), and descriptions of small folders.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::Cursor;

use serde_json::{Value, json};

use crate::describe::describe;
use crate::disk::{Disk, Entry, File, Source};

/// Files in memory.
#[derive(Default)]
struct Here {
    files: BTreeMap<String, Vec<u8>>,
    opened: RefCell<Vec<String>>,
}
impl File for Cursor<Vec<u8>> {
    fn size(&self) -> u64 {
        self.get_ref().len() as u64
    }
}
impl Source for Here {
    fn open(&self, path: &str) -> Option<Box<dyn File>> {
        self.opened.borrow_mut().push(path.to_owned());
        self.files.get(path).map(|b| Box::new(Cursor::new(b.clone())) as _)
    }
    fn list(&self, folder: &str) -> Vec<Entry> {
        let mut all: Vec<Entry> = Vec::new();
        for (p, b) in &self.files {
            let Some(rest) = p.strip_prefix(folder).and_then(|r| r.strip_prefix('/')) else { continue };
            let e = match rest.split_once('/') {
                Some((f, _)) => Entry { name: f.into(), size: 0, folder: true },
                None => Entry { name: rest.into(), size: b.len() as u64, folder: false },
            };
            if !all.contains(&e) {
                all.push(e);
            }
        }
        all
    }
}
impl Here {
    fn with(mut self, path: &str, b: impl Into<Vec<u8>>) -> Self {
        self.files.insert(format!("models/llm/{path}"), b.into());
        self
    }
    fn says(&self, path: &str, whole: bool) -> Value {
        describe(&Disk::new(self), &format!("models/llm/{path}"), whole).unwrap().0
    }
}

/// The same numbers, those of 32 bits as they are in 32 bits.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => a.as_f64().unwrap() as f32 == b.as_f64().unwrap() as f32,
        (Value::Array(a), Value::Array(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b)),
        (Value::Object(a), Value::Object(b)) => a.len() == b.len() && a.iter().all(|(k, v)| b.get(k).is_some_and(|w| same(v, w))),
        _ => a == b,
    }
}

/// A safetensors file of these tensors, none of their bytes.
fn weights(t: &[(&str, &str, &[u64])]) -> Vec<u8> {
    let h: serde_json::Map<String, Value> = t.iter().map(|(k, d, s)| ((*k).to_owned(), json!({"dtype": d, "shape": s, "data_offsets": [0, 0]}))).collect();
    let j = serde_json::to_vec(&h).unwrap();
    [&(j.len() as u64).to_le_bytes()[..], &j].concat()
}

#[test]
fn networks_as_the_engine_reads_them() {
    let all: Vec<Value> = serde_json::from_str(include_str!("../testdata/networks.json")).unwrap();
    assert!(all.len() > 10);
    for m in &all {
        let c = crate::config::load(&m["config"]).unwrap_or_else(|e| panic!("{}: {e}", m["name"]));
        let mut want = m["network"].clone();
        // (which layers run several times is said beside the configuration)
        want.as_object_mut().unwrap().remove("loop");
        let got = c.says();
        assert!(same(&got, &want), "{}:\n{got}\n{want}", m["name"]);
    }
}

#[test]
fn folders_as_they_are_published() {
    let all: Vec<Value> = serde_json::from_str(include_str!("../testdata/networks.json")).unwrap();
    let mut seen = 0;
    for m in &all {
        let name = m["name"].as_str().unwrap();
        let mistral = m["config"].get("gdp").is_some();
        let eyes = ["model.visual.patch_embed.proj.weight", "model.vision_tower.patch_embedder.patch_embedding.weight", "vision_encoder.patch_conv.weight"];
        let t: Vec<(&str, &str, &[u64])> = eyes.iter().map(|e| (*e, "BF16", &[1u64][..])).chain([("model.layers.0.mlp.gate_proj.weight", "BF16", &[2u64, 2][..])]).collect();
        let here = Here::default().with(&format!("{name}/{}", if mistral { "params.json" } else { "config.json" }), m["config"].to_string()).with(&format!("{name}/{}", if mistral { "consolidated.safetensors" } else { "model.safetensors" }), weights(&t))
            .with(&format!("{name}/{}", if mistral { "tekken.json" } else { "tokenizer.json" }), "{}");
        let d = here.says(name, false);
        if !crate::model::TYPES.contains(&d["kind"].as_str().unwrap_or("")) {
            assert!(d["kind"].is_null() && d["refused"].as_str().unwrap().contains("is not one korat-llm runs"), "{name}: {d}");
            continue;
        }
        assert_eq!((&d["refused"], &d["model"]), (&Value::Null, &json!(format!("models/llm/{name}"))), "{name}");
        // (nothing but headers and small files: a first look has no tokenizer in it)
        assert!(!here.opened.borrow().iter().any(|p| p.contains("token") || p.contains("tekken")), "{name}: {:?}", here.opened.borrow());
        let Some(want) = m.get("sight") else { continue };
        let mut s = d["sight"].clone();
        s.as_object_mut().unwrap().remove("film");
        if let Some(v) = s.get_mut("videos").and_then(Value::as_object_mut) {
            v.retain(|k, _| k != "fps" && k != "frames");
        }
        for t in s["tokens"].as_object_mut().unwrap().values_mut() {
            assert!(t["name"].is_string());
            *t = t["id"].take();
        }
        s["tokens"].as_object_mut().unwrap().retain(|_, v| !v.is_null());
        assert!(same(&s, want), "{name}:\n{s}\n{want}");
        seen += 1;
    }
    assert!(seen >= 5, "{seen}");
}

#[test]
fn what_a_path_means() {
    let all: Vec<Value> = serde_json::from_str(include_str!("../testdata/networks.json")).unwrap();
    let nine = &all.iter().find(|m| m["name"] == "Qwen3.5-9B").unwrap()["config"];
    let here = Here::default().with("a/config.json", nine.to_string()).with("a/model.safetensors", weights(&[("x", "BF16", &[1])])).with("a/tokenizer.json", "{}")
        .with("a-DFlash/config.json", json!({"hidden_size": 4096, "dflash_config": {"selector_rank": 256, "block_size": 16}}).to_string()).with("text/config.json", json!({"model_type": "llama"}).to_string()).with("notes.gguf", "GGUF").with("empty/readme.txt", "x");
    let a = here.says("a", false);
    assert_eq!((here.says("a/model.safetensors", false), a["files"]["guesses"].clone()), (a.clone(), json!([{"file": "models/llm/a-DFlash", "most": 15}])));
    assert_eq!(a["words"]["tokenizer"], json!({"file": "models/llm/a/tokenizer.json", "form": "tokenizer"}));
    // (none of them a model, and why where a folder was asked for)
    for (p, why) in [("text", "model_type llama"), ("empty", "not a model folder"), ("a-DFlash", "drafter"), ("notes.gguf", "null"), ("nowhere", "null")] {
        let d = here.says(p, false);
        assert!(d["kind"].is_null() && d["refused"].to_string().contains(why), "{p}: {d}");
    }
}

/// A text that leaves a plugin loses what nobody sees: a token of such signs is written in ASCII.
#[test]
fn plain_json() {
    let v = json!({"a\u{202e}\u{feff}\u{7f}\u{1f600}": "\u{120}é\n"});
    let t = crate::plain(&v);
    assert!(t.is_ascii() && !t.contains('\n'), "{t}");
    assert_eq!(serde_json::from_str::<Value>(&t).unwrap(), v);
}
