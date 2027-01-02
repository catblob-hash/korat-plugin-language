//! How a model sees: the encoder of its pictures and videos as numbers, how they are cut for it, and the tokens they stand for in its prompts. `form` is the encoder's and, with it, how a prompt
//! has them (engine/src/llm/sight.h; the back end's sight.rs).
//!
//! The makers' code this follows: transformers' processors of Qwen3-VL (Qwen3.5's too), mistral-common for NemoChonk's pictures, transformers' of Muse Glimmer with what 1.5's makers changed
//! for vLLM and SGLang (blocks of 56 pixels in a video).

use serde_json::{Map, Value, json};

use crate::config::{Out, or, text_part};
use crate::gguf::Gguf;
use crate::model::{CHONK, MUSE, Model};

/// An encoder file's kind. (The makers' own file has it under the second name.)
pub fn projector(g: &Gguf) -> &str {
    ["clip.projector_type", "clip.vision.projector_type"].map(|k| g.str(k)).into_iter().find(|t| !t.is_empty()).unwrap_or("")
}

/// None: it takes text alone. `eyes`: the file of its encoder, where that is not among its own weights.
pub fn of(m: &Model, eyes: Option<&str>) -> Out<Option<Value>> {
    if m.gguf.is_none() && !m.has_eyes() { Ok(None) } else { by_configuration(m, eyes) }
}

/// ... whether its weights are there or not.
pub fn by_configuration(m: &Model, eyes: Option<&str>) -> Out<Option<Value>> {
    let top = match (&m.gguf, eyes.and_then(|p| m.d.gguf(p))) {
        (Some(g), Some(e)) => from_encoder(&m.kind, g, &e)?,
        (Some(_), None) => return Ok(None),
        (None, _) => m.top.clone(),
    };
    let v = &top["vision_config"];
    if !v.is_object() {
        return Ok(None);
    }
    let (mut s, tokens) = match m.kind.as_str() {
        CHONK => mistral(v)?,
        MUSE => muse(&top, v)?,
        _ => {
            let of = v["model_type"].as_str().unwrap_or(m.kind.as_str());
            if !top["text_config"].is_object() || !["qwen3_vl", "qwen3_5", "qwen4"].iter().any(|p| of.starts_with(p)) {
                return Ok(None);
            }
            qwen(of, v)?
        }
    };
    let text = text_part(&top);
    s["out"] = json!(or(text, "hidden_size", or(&top, "hidden_size", 0i64)?)?);
    // (by the number its configuration has, and by their texts)
    s["tokens"] = tokens.iter().map(|(k, key, name)| ((*k).to_owned(), top.get(*key).filter(|i| i.is_u64()).map_or_else(|| json!({"name": name}), |i| json!({"id": i, "name": name})))).collect::<Map<_, _>>().into();
    cut(m, &mut s)?;
    Ok(Some(s))
}

type Tokens = &'static [(&'static str, &'static str, &'static str)];

fn numbers(form: &str, v: &Value, heads: &[&str], layers: &[&str], patch: i64) -> Out<Value> {
    let first = |keys: &[&str]| keys.iter().find_map(|k| v[*k].as_i64());
    let need = |what: &str, n: Option<i64>| n.filter(|n| (1..=1 << 20).contains(n)).ok_or_else(|| format!("vision_config: no {what}"));
    let s = json!({"form": form, "width": need("hidden_size", first(&["hidden_size", "embed_dim", "width"]))?, "heads": need("num_heads", first(heads))?, "layers": need("depth", first(layers))?, "mlp": need("intermediate_size", first(&["intermediate_size"]))?,
        "patch": need("patch_size", Some(or(v, "patch_size", patch)?))?});
    Ok(s)
}

fn theta(v: &Value, none: f64) -> Out<f64> {
    if v["rope_parameters"].is_object() { or(&v["rope_parameters"], "rope_theta", none) } else { Ok(none) }
}

/// Qwen3.5's (Qwen4's class is that, line for line).
fn qwen(of: &str, v: &Value) -> Out<(Value, Tokens)> {
    let mut s = numbers("qwen", v, &["num_heads", "num_attention_heads"], &["depth", "num_hidden_layers"], 16)?;
    if or(v, "hidden_act", "gelu_pytorch_tanh".to_owned())? != "gelu_pytorch_tanh" {
        return Err("a vision encoder of another activation than GELU by tanh".into());
    }
    s["steps"] = json!(or(v, "temporal_patch_size", 2i64)?);
    s["merge"] = json!(or(v, "spatial_merge_size", 2i64)?);
    s["places"] = json!((or(v, "num_position_embeddings", 2304i64)?.max(0) as f64).sqrt().round() as i64);
    s["deep"] = json!(or(v, "deepstack_visual_indexes", if of.starts_with("qwen3_vl") { vec![8i64, 16, 24] } else { vec![] })?);
    s["theta"] = json!(theta(v, 10000.0)?);
    Ok((s, &[("image", "image_token_id", "<|image_pad|>"), ("video", "video_token_id", "<|video_pad|>"), ("open", "vision_start_token_id", "<|vision_start|>"), ("close", "vision_end_token_id", "<|vision_end|>")]))
}

/// NemoChonk's: Mistral's Pixtral, a token behind each line of rows.
fn mistral(v: &Value) -> Out<(Value, Tokens)> {
    let mut s = numbers("mistral", v, &["num_attention_heads"], &["num_hidden_layers"], 14)?;
    if or(v, "mm_projector_id", String::new())? != "patch_merge" || !or(v, "add_pre_mm_projector_layer_norm", false)? || or(v, "adapter_bias", true)? || or(v, "num_channels", 3i64)? != 3 {
        return Err("a vision encoder of a form this engine does not have (projector)".into());
    }
    s["merge"] = json!(or(v, "spatial_merge_size", 2i64)?);
    s["theta"] = json!(theta(v, or(v, "rope_theta", 10000.0)?)?);
    s["tanh"] = json!(or(v, "projector_gelu_tanh_approximate", false)?);
    s["pictures"] = json!({"longest": or(v, "max_image_size", 1540i64)?});
    Ok((s, &[("image", "image_token_id", "[IMG]"), ("line", "image_break_token_id", "[IMG_BREAK]"), ("last", "image_end_token_id", "[IMG_END]")]))
}

/// Muse Glimmer's. 1.5 has its videos in larger blocks, and more of them; its files say so, and a GGUF file's encoder which of the two it is.
fn muse(top: &Value, v: &Value) -> Out<(Value, Tokens)> {
    let mut s = numbers("muse", v, &["num_attention_heads"], &["num_hidden_layers"], 14)?;
    let layers = s["layers"].as_i64().unwrap_or(0);
    let whole: Vec<bool> = match v["layer_types"].as_array() {
        Some(l) => l.iter().map(|k| k == "full_attention").collect(),
        None => (0..layers).map(|i| i % 4 == 3 || i == layers - 1).collect(),
    };
    let ratio = or(v, "video_compression_ratio", 1i64)?;
    let pool = (1..64).find(|p| p * p >= ratio).unwrap_or(1);
    let (merge, window) = (or(v, "merge_size", 2i64)?, or(v, "pos_emb_height", 32i64)?);
    if or(v, "hidden_act", "gelu".to_owned())? != "gelu" || or(top, "projector_hidden_act", "gelu".to_owned())? != "gelu" {
        return Err("a vision encoder of another activation than GELU".into());
    }
    if whole.len() as i64 != layers || or(v, "pos_emb_width", 32i64)? != window || pool * pool != ratio || merge < 1 || window % (merge * pool) != 0 || or(v, "patch_temporal", 2i64)? != 2 {
        return Err("a vision encoder of a form this engine does not have (blocks, positions, video_compression_ratio)".into());
    }
    let t = text_part(top);
    for (k, x) in [("steps", json!(2)), ("merge", json!(merge)), ("window", json!(window)), ("pool", json!(pool)), ("whole", json!(whole.iter().map(|w| if *w { '1' } else { '0' }).collect::<String>())), ("eps", json!(or(v, "layer_norm_eps", 1e-5f64)?)),
        // (of the norm behind the adapter)
        ("merge_eps", json!(or(t, "rms_norm_eps", 1e-5f64)?)), ("upright", json!(or(v, "use_ij_pos_encoding", false)?)), ("pairs", json!(or(v, "rope_pairs", false)?)), ("theta", json!(theta(v, or(v, "rope_theta", 10000.0)?)?))] {
        s[k] = x;
    }
    s["film"] = json!(["<|vid_start|>", "<|vid_frame_separator|>", "<|vid_end|>"]);
    Ok((s, &[("image", "image_token_id", "<|patch|>"), ("video", "video_token_id", "<|video|>"), ("open", "image_start_token_id", "<|image_start|>"), ("close", "image_end_token_id", "<|image_end|>")]))
}

/// The makers' processor: its files beside the weights; what they do not say as its class has it.
fn cut(m: &Model, s: &mut Value) -> Out<()> {
    let all = m.json("processor_config.json");
    let part = |k: &str, f: &str| if all[k].is_object() { all[k].clone() } else { m.json(f) };
    let (p, v) = (part("image_processor", "preprocessor_config.json"), part("video_processor", "video_preprocessor_config.json"));
    let int = |j: &Value, k: &str, none: i64| j[k].as_i64().unwrap_or(none);
    let size = |j: &Value, none: (i64, i64)| (int(j, "min_pixels", int(&j["size"], "shortest_edge", none.0)), int(j, "max_pixels", int(&j["size"], "longest_edge", none.1)));
    let form = s["form"].as_str().unwrap_or("").to_owned();
    // (CLIP's colours, or a half)
    let (mean, std) = if form == "mistral" { ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]) } else { ([0.5; 3], [0.5; 3]) };
    let colours = |k: &str, none: [f64; 3]| p[k].as_array().filter(|l| l.len() == 3 && l.iter().all(Value::is_number)).map_or(json!(none), |l| json!(l));
    let mut pictures = json!({"mean": colours("image_mean", mean), "std": colours("image_std", std)});
    match form.as_str() {
        "qwen" => {
            (pictures["least"], pictures["most"]) = { let (a, b) = size(&p, (65536, 16777216)); (json!(a), json!(b)) };
            let (a, b) = size(&v, (4096, 25165824));
            s["videos"] = json!({"least": a, "most": b, "fps": v["fps"].as_f64().unwrap_or(2.0), "frames": [int(&v, "min_frames", 4).max(1), int(&v, "max_frames", 768).max(1)]});
        }
        "mistral" => pictures["longest"] = json!(int(&p["size"], "longest_edge", s["pictures"]["longest"].as_i64().unwrap_or(1540))),
        _ => {
            let pool = s["pool"].as_i64().unwrap_or(1);
            pictures["cells"] = json!(int(&p, "max_image_tokens", 4096).max(1));
            s["videos"] = json!({"cells": int(&v, "max_video_frame_tokens", if pool > 1 { 256 } else { 144 }).max(1), "fps": v["fps"].as_f64().unwrap_or(2.0), "frames": [2, int(&v, "num_frames", if pool > 1 { 600 } else { 96 }).max(1)]});
        }
    }
    s["pictures"] = pictures;
    Ok(())
}

/// The config.json of a GGUF model with an encoder beside it (llama.cpp's `mmproj`), whose tokens no file names. What the file does not say llama.cpp has in its code, by the projector's name.
fn from_encoder(kind: &str, g: &Gguf, e: &Gguf) -> Out<Value> {
    let arch = g.str("general.architecture");
    let n = |k: &str| e.uint(&format!("clip.vision.{k}")).unwrap_or(0);
    let real = |g: &Gguf, k: &str, none: f64| g.kv.get(k).and_then(Value::as_f64).map_or(none, |x| format!("{x:.8e}").parse().unwrap_or(x));
    let width = g.hidden().ok_or("no embedding_length")?;
    let rows = |t: &str| e.tensor(t).and_then(|t| t.dims.get(1).copied()).ok_or_else(|| format!("the encoder's file has no {t}"));
    let mut c = json!({"model_type": kind, "text_config": {"hidden_size": width, "rms_norm_eps": real(g, &format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5)}});
    let tokens: &[(&str, u32)] = match kind {
        CHONK => {
            c["vision_config"] = json!({"hidden_size": n("embedding_length"), "intermediate_size": n("feed_forward_length"), "num_hidden_layers": n("block_count"), "num_attention_heads": n("attention.head_count"), "patch_size": n("patch_size"),
                "max_image_size": n("preproc_image_size"), "spatial_merge_size": n("spatial_merge_size"), "rope_theta": real(e, "clip.rope.freq_base", 10000.0), "mm_projector_id": "patch_merge", "add_pre_mm_projector_layer_norm": true,
                "adapter_bias": false, "projector_gelu_tanh_approximate": true});
            &[("image_token_id", 10), ("image_break_token_id", 12), ("image_end_token_id", 13)]
        }
        MUSE => {
            let places = rows("v.position_embd.weight")?;
            let side = (places as f64).sqrt().round() as u64;
            if side * side != places {
                return Err(format!("{places} positions are no square"));
            }
            let later = projector(e) == "muse-glimmer-1.5";
            c["vision_config"] = json!({"num_hidden_layers": n("block_count"), "hidden_size": n("embedding_length"), "intermediate_size": n("feed_forward_length"), "num_attention_heads": n("attention.head_count"), "patch_size": n("patch_size"),
                "merge_size": n("spatial_merge_size").max(2), "patch_temporal": 2, "pos_emb_height": side, "pos_emb_width": side, "layer_norm_eps": real(e, "clip.vision.attention.layer_norm_epsilon", 1e-5), "rope_pairs": true,
                "use_ij_pos_encoding": later, "video_compression_ratio": if later { 4 } else { 1 }});
            &[("image_token_id", 200092), ("video_token_id", 200091), ("image_start_token_id", 200080), ("image_end_token_id", 200081)]
        }
        _ => {
            let deep = e.kv.get("clip.vision.is_deepstack_layers").and_then(Value::as_array).into_iter().flatten().enumerate().filter(|(_, x)| **x == true || **x == 1).map(|(i, _)| i).collect::<Vec<_>>();
            c["vision_config"] = json!({"model_type": "qwen3_5", "depth": n("block_count"), "hidden_size": n("embedding_length"), "intermediate_size": n("feed_forward_length"), "num_heads": n("attention.head_count"), "patch_size": n("patch_size"),
                "spatial_merge_size": n("spatial_merge_size").max(2), "temporal_patch_size": 2, "num_position_embeddings": rows("v.position_embd.weight")?, "deepstack_visual_indexes": deep});
            &[("image_token_id", 248056), ("video_token_id", 248057), ("vision_start_token_id", 248053), ("vision_end_token_id", 248054)]
        }
    };
    for (k, id) in tokens {
        c[*k] = json!(id);
    }
    Ok(c)
}
