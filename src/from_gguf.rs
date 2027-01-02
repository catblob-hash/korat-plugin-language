//! The config.json a GGUF file's language model stands for, by its metadata (llama.cpp's names) and the tensors it has.

use std::collections::{HashMap, HashSet};

use serde_json::{Value, json};

use crate::config::Out;
use crate::gguf::Gguf;

/// A file's metadata as they are read here, and the names of the tensors of all its parts.
pub struct Meta<'a> {
    pub g: &'a Gguf,
    /// of the parts behind the first
    more: Vec<Gguf>,
    names: HashSet<String>,
    /// config.json, where the file has it in it whole
    pub inside: Option<String>,
    /// tensors by their shapes, where it tells them otherwise (audio.cpp)
    shapes: HashMap<String, Vec<u64>>,
}

/// A number as it stands in the metadata (of a list the first; a text that is one).
fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64().map(nine),
        Value::String(s) => s.trim_start().parse().ok(),
        Value::Array(l) => number(l.first()?),
        _ => None,
    }
}

/// An fp32 number by its nine digits: what it was written as, not the nearest fp64 (1e-6, not 9.99999997475e-07).
fn nine(x: f64) -> f64 {
    if x.fract() == 0.0 && x.abs() < 1e9 { x } else { format!("{x:.8e}").parse().unwrap_or(x) }
}

impl<'a> Meta<'a> {
    /// `more`: the headers of the parts behind the first.
    pub fn new(g: &'a Gguf, more: Vec<Gguf>, inside: Option<String>) -> Self {
        let names = g.tensors.iter().chain(more.iter().flat_map(|m| &m.tensors)).map(|t| t.name.clone()).collect();
        let mut shapes = HashMap::new();
        for (k, v) in &g.kv {
            if let (Some(n), Some(s)) = (k.strip_prefix("comfy.gguf.orig_shape."), v.as_array()) {
                shapes.insert(n.to_owned(), s.iter().filter_map(Value::as_u64).collect());
            }
        }
        Meta { g, more, names, inside, shapes }
    }

    pub fn has(&self, k: &str) -> bool {
        self.g.kv.get(k).is_some_and(|v| v != "")
    }
    pub fn has_tensor(&self, n: &str) -> bool {
        self.names.contains(n)
    }
    pub fn text(&self, k: &str) -> Option<String> {
        match self.g.kv.get(k)? {
            Value::String(s) if s.is_empty() => None,
            Value::String(s) => Some(s.clone()),
            v => Some(v.to_string()),
        }
    }
    pub fn real(&self, k: &str) -> Out<f64> {
        self.g.kv.get(k).and_then(number).ok_or_else(|| format!("no {k}"))
    }
    pub fn num(&self, k: &str) -> Out<i64> {
        let f = self.real(k)?;
        if f.abs() < 2147483648.0 { Ok(f as i64) } else { Err(format!("{k}: {f}")) }
    }
    pub fn num_or(&self, k: &str, none: i64) -> Out<i64> {
        if self.has(k) { self.num(k) } else { Ok(none) }
    }
    /// Whole numbers or switches (empty: it is not there).
    pub fn list(&self, k: &str) -> Out<Vec<i64>> {
        let one = |v: &Value| v.as_bool().map(i64::from).or_else(|| number(v).map(|f| f as i64)).ok_or_else(|| format!("{k}: {v}"));
        match self.g.kv.get(k) {
            None if self.g.arrays.contains_key(k) => Err(format!("{k}: too many")),
            None => Ok(Vec::new()),
            Some(Value::Array(l)) => l.iter().map(one).collect(),
            Some(v) => one(v).map(|n| vec![n]),
        }
    }
    /// The rows of a matrix.
    pub fn rows(&self, n: &str) -> Out<u64> {
        if let Some(s) = self.shapes.get(n) {
            return s.first().copied().ok_or_else(|| format!("{n}: no shape"));
        }
        let t = std::iter::once(self.g).chain(&self.more).find_map(|g| g.tensor(n)).ok_or_else(|| format!("no tensor {n}"))?;
        // (some write all four of ggml's dimensions)
        let s = t.shape();
        let s = if self.is_text() { &s[s.iter().take_while(|d| **d == 1).count().min(s.len().saturating_sub(2))..] } else { &s[..] };
        s.first().copied().ok_or_else(|| format!("{n}: no shape"))
    }
    fn is_text(&self) -> bool {
        ["qwen35", "qwen3vl", "qwen3", "qwen35moe", "gemma4", "qwen4exp", "qwen3next", "nemochonk", "muse-glimmer"].contains(&self.g.str("general.architecture"))
    }
}

/// The layers of a looped model's file that are counted by visits: so many blocks more than layers.
fn visits(m: &Meta, arch: &str) -> Out<i64> {
    let (n, d) = (format!("{arch}.loop.length"), format!("{arch}.loop.depth"));
    if m.has(&n) && m.has(&d) { Ok(m.num(&n)? * (m.num(&d)? - 1)) } else { Ok(0) }
}

/// config.json (NemoChonk's: params.json) as the metadata say it.
pub fn config(m: &Meta) -> Out<Value> {
    let parse = |t: &str| serde_json::from_str::<Value>(t).map_err(|e| format!("the config.json in it: {e}"));
    if let Some(c) = m.text("korat.config") {
        return parse(&c);
    }
    let arch = m.g.str("general.architecture").to_owned();
    match arch.as_str() {
        "nemochonk" => return crate::chonk::params_of(m),
        // (audio.cpp keeps the published files in its own)
        "audiocpp" if m.text("audiocpp.model_spec.family").as_deref() == Some("fish_drama3") => return m.inside.as_deref().ok_or_else(|| "no config.json in it".to_owned()).and_then(parse),
        "audiocpp" => return Err(format!("audio.cpp's {}", m.g.str("audiocpp.model_spec.family"))),
        "drama3" => return drama(m),
        _ => {}
    }
    let key = |k: &str| format!("{arch}.{k}");
    let (num, real, has, list) = (|k: &str| m.num(&key(k)), |k: &str| m.real(&key(k)), |k: &str| m.has(&key(k)), |k: &str| m.list(&key(k)));
    let extra = visits(m, &arch)?;
    // (from there on a layer's block has the visits before it counted in)
    let first_end = if extra != 0 { num("loop.start")? + num("loop.length")? } else { i64::MAX };
    let layers = num("block_count")? - m.num_or(&key("nextn_predict_layers"), 0)? - extra;
    if !(0..=4096).contains(&layers) {
        return Err(format!("{layers} layers"));
    }
    let heads = num("attention.head_count")?;
    let mut j = json!({
        "hidden_size": num("embedding_length")?, "num_hidden_layers": layers, "vocab_size": m.rows("token_embd.weight")?, "rms_norm_eps": real("attention.layer_norm_rms_epsilon")?, "num_attention_heads": heads,
        "num_key_value_heads": if has("attention.head_count_kv") { num("attention.head_count_kv")? } else { heads },
        "head_dim": if has("attention.key_length") { num("attention.key_length")? } else { num("embedding_length")?.checked_div(heads).ok_or("attention.head_count: 0")? },
        "max_position_embeddings": num("context_length")?, "tie_word_embeddings": !m.has_tensor("output.weight"),
    });
    if has("feed_forward_length") {
        j["intermediate_size"] = json!(num("feed_forward_length")?);
    }
    if m.has("tokenizer.ggml.eos_token_id") {
        j["eos_token_id"] = json!(m.num("tokenizer.ggml.eos_token_id")?);
    }
    let mut rope = json!({"rope_theta": if has("rope.freq_base") { real("rope.freq_base")? } else { 10000.0 }});
    // the scaling of a whole head's RoPE
    match m.text(&key("rope.scaling.type")).as_deref().unwrap_or("none") {
        "yarn" => {
            rope["rope_type"] = json!("yarn");
            rope["factor"] = json!(real("rope.scaling.factor")?);
            rope["original_max_position_embeddings"] = json!(num("rope.scaling.original_context_length")?);
            for (k, to) in [("rope.scaling.yarn_beta_fast", "beta_fast"), ("rope.scaling.yarn_beta_slow", "beta_slow"), ("rope.scaling.yarn_attn_factor", "attention_factor")] {
                if has(k) {
                    rope[to] = json!(real(k)?);
                }
            }
            // (mscale is taken for the same as mscale_all_dim, as llama.cpp does)
            if has("rope.scaling.yarn_log_multiplier") && real("rope.scaling.yarn_log_multiplier")? != 0.0 {
                let x = json!(real("rope.scaling.yarn_log_multiplier")?);
                (rope["mscale"], rope["mscale_all_dim"]) = (x.clone(), x);
            }
        }
        "linear" => (rope["rope_type"], rope["factor"]) = (json!("linear"), json!(real("rope.scaling.factor")?)),
        "none" => {}
        t => return Err(format!("RoPE scaling {t}")),
    }
    // layers of linear attention among those of attention, and the experts of a mixture
    let delta = |j: &mut Value, rope: &mut Value, turned: bool| -> Out<()> {
        rope["rope_type"] = json!("default");
        rope["partial_rotary_factor"] = json!(num("rope.dimension_count")? as f64 / num("attention.key_length")? as f64);
        let s = list("rope.dimension_sections").unwrap_or_default();
        if s.len() >= 3 {
            rope["mrope_section"] = json!(&s[..3]);
        }
        let at = |l: i64| if turned && l >= first_end { l + extra } else { l };
        j["layer_types"] = (0..layers).map(|l| if m.has_tensor(&format!("blk.{}.ssm_out.weight", at(l))) { "linear_attention" } else { "full_attention" }).collect();
        let nv = num("ssm.time_step_rank")?;
        for (k, v) in [("linear_num_key_heads", num("ssm.group_count")?), ("linear_num_value_heads", nv), ("linear_key_head_dim", num("ssm.state_size")?), ("linear_value_head_dim", num("ssm.inner_size")?.checked_div(nv).ok_or("ssm.time_step_rank: 0")?),
            ("linear_conv_kernel_dim", num("ssm.conv_kernel")?)] {
            j[k] = json!(v);
        }
        Ok(())
    };
    let experts = |j: &mut Value| -> Out<()> {
        for (k, v) in [("num_experts", "expert_count"), ("num_experts_per_tok", "expert_used_count"), ("moe_intermediate_size", "expert_feed_forward_length")] {
            j[k] = json!(num(v)?);
        }
        j["norm_topk_prob"] = json!(true);
        Ok(())
    };
    // (a layer sees a window, or everything)
    let windows = || -> Out<Vec<bool>> {
        let w = list("attention.sliding_window_pattern")?;
        if (w.len() as i64) < layers { Err(format!("attention.sliding_window_pattern of {} layers", w.len())) } else { Ok(w[..layers as usize].iter().map(|x| *x != 0).collect()) }
    };
    let kinds = |w: &[bool]| -> Value { w.iter().map(|w| if *w { "sliding_attention" } else { "full_attention" }).collect() };
    match arch.as_str() {
        "qwen3" => j["model_type"] = json!("qwen3"),
        "qwen35" | "qwen35moe" | "qwen3next" => {
            j["model_type"] = json!(match arch.as_str() { "qwen35" => "qwen3_5_text", "qwen35moe" => "qwen3_5_moe_text", _ => "qwen3_next" });
            delta(&mut j, &mut rope, true)?;
            j["full_attention_interval"] = json!(num("full_attention_interval")?);
            if arch != "qwen35" {
                experts(&mut j)?;
                if has("expert_shared_feed_forward_length") {
                    j["shared_expert_intermediate_size"] = json!(num("expert_shared_feed_forward_length")?);
                }
            }
        }
        // (Qwen4 and Qwen3.8-Flash-Next: one class in transformers)
        "qwen4exp" => {
            j["model_type"] = json!("qwen4_moe_text");
            delta(&mut j, &mut rope, false)?;
            experts(&mut j)?;
            for (k, v) in [("shared_expert_intermediate_size", "expert_shared_feed_forward_length"), ("hc_count", "hyper_connection.count"), ("hc_lowrank", "hyper_connection.low_rank"), ("indexer_n_heads", "attention.indexer.head_count"),
                ("indexer_head_dim", "attention.indexer.key_length"), ("indexer_budget", "attention.indexer.top_k")] {
                j[k] = json!(num(v)?);
            }
            (j["output_gate_type"], j["indexer_kv_heads"]) = (json!("sigmoid"), json!(1));
            let mut ratio = 0;
            for r in list("attention.compress_ratios")?.into_iter().take(layers as usize).filter(|r| *r != 0) {
                if ratio != 0 && r != ratio {
                    return Err(format!("attention.compress_ratios {ratio} and {r}"));
                }
                ratio = r;
            }
            if ratio == 0 {
                return Err("attention.compress_ratios".into());
            }
            j["indexer_compress_ratio"] = json!(ratio);
            if has("ple.layers") {
                let l = list("ple.layers")?;
                if l.len() != 1 {
                    return Err(format!("n-gram tables in {} layers", l.len()));
                }
                let (n, h) = (num("ple.ngram_size")?, num("ple.heads_per_ngram")?);
                j["ple_layer_ids"] = json!([l[0] + 1]);
                for (k, v) in [("ngram_size", n), ("heads_per_ngram", h), ("ple_conv_kernel_size", num("ple.conv_kernel")?), ("ple_embed_dim", num("embedding_length_per_layer_input")? * (n - 1) * h), ("ple_eos_token_id", num("ple.eos_token_id")?)] {
                    j[k] = json!(v);
                }
            }
        }
        "muse-glimmer" => {
            j["model_type"] = json!("muse_glimmer_text");
            let w = windows()?;
            j["layer_types"] = kinds(&w);
            // (no positions in the layers that see everything)
            let base = if has("rope.freq_base_swa") { real("rope.freq_base_swa")? } else { real("rope.freq_base")? };
            j["layer_rope_theta"] = w.iter().map(|w| if *w { base } else { 0.0 }).collect();
            j["sliding_window"] = json!(num("attention.sliding_window")?);
            j["output_multiplier"] = json!(real("logit_scale")?);
            if has("final_logit_softcapping") {
                j["final_logit_softcapping"] = json!(real("final_logit_softcapping")?);
            }
        }
        "gemma4" => {
            j["model_type"] = json!("gemma4_text");
            let (w, kv, ffn) = (windows()?, list("attention.head_count_kv")?, list("feed_forward_length")?);
            let (full, slid) = (w.iter().position(|w| !w), w.iter().position(|w| *w));
            let of = |l: Option<usize>| -> Out<i64> {
                match l {
                    Some(l) if kv.len() > 1 => kv.get(l).copied().ok_or_else(|| "attention.head_count_kv: too few".to_owned()),
                    Some(_) if kv.len() == 1 => Ok(kv[0]),
                    _ => Ok(1),
                }
            };
            j["layer_types"] = kinds(&w);
            let same = full.is_some_and(|l| !m.has_tensor(&format!("blk.{l}.attn_v.weight")));
            for (k, v) in [("sliding_window", num("attention.sliding_window")?), ("global_head_dim", num("attention.key_length")?), ("head_dim", num("attention.key_length_swa")?), ("num_key_value_heads", of(slid)?), ("num_global_key_value_heads", of(full)?),
                ("num_kv_shared_layers", m.num_or(&key("attention.shared_kv_layers"), 0)?), ("hidden_size_per_layer_input", m.num_or(&key("embedding_length_per_layer_input"), 0)?)] {
                j[k] = json!(v);
            }
            j["attention_k_eq_v"] = json!(same);
            if !same && of(full)? != of(slid)? {
                return Err(format!("{} K / V heads in the layers without a window, {} in the others", of(full)?, of(slid)?));
            }
            if let Some(n) = ffn.first() {
                j["intermediate_size"] = json!(n);
            }
            if has("final_logit_softcapping") {
                j["final_logit_softcapping"] = json!(real("final_logit_softcapping")?);
            }
            if m.num_or(&key("expert_count"), 0)? > 0 {
                j["enable_moe_block"] = json!(true);
            }
            // (the full layers turn a quarter of their dims: rope_freqs has 1 for those and 1e30 for the others)
            rope["rope_type"] = json!("proportional");
            rope["partial_rotary_factor"] = json!(0.25);
            j["rope_parameters"] = json!({"full_attention": rope, "sliding_attention": {"rope_type": "default", "rope_theta": if has("rope.freq_base_swa") { real("rope.freq_base_swa")? } else { 10000.0 }}});
        }
        a => return Err(format!("a language model of architecture {a} is not read from GGUF")),
    }
    if j.get("rope_parameters").is_none() {
        j["rope_parameters"] = rope;
    }
    Ok(j)
}

/// Drama 3 as speech.cpp has it: the numbers under the published names, a part of them.
fn drama(m: &Meta) -> Out<Value> {
    let num = |k: &str| m.num_or(&format!("drama3.{k}"), 0);
    let real = |k: &str| if m.has(&format!("drama3.{k}")) { m.real(&format!("drama3.{k}")) } else { Ok(0.0) };
    let (mut t, mut a) = (json!({}), json!({}));
    for k in ["hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim", "num_experts",
        "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size", "vocab_size", "max_position_embeddings"] {
        t[k] = json!(num(&format!("text.{k}"))?);
    }
    t["model_type"] = json!("fish_omni_text");
    t["layer_types"] = (0..num("text.num_hidden_layers")?.clamp(0, 4096)).map(|l| if m.has_tensor(&format!("blk.{l}.ssm_in_qkv")) { "linear_attention" } else { "full_attention" }).collect();
    t["norm_topk_prob"] = json!(m.text("drama3.text.norm_topk_prob").is_none_or(|v| v == "true"));
    t["rms_norm_eps"] = json!(1e-6); // (kept there as fp32)
    t["tie_word_embeddings"] = json!(false);
    let share = |p: &str| -> Out<f64> { Ok(num(&format!("{p}.rotary_dim"))? as f64 / num(&format!("{p}.head_dim"))? as f64) };
    t["rope_parameters"] = json!({"rope_type": "default", "rope_theta": real("text.rope_theta")?, "partial_rotary_factor": share("text")?});
    for k in ["dim", "n_head", "n_local_heads", "head_dim", "intermediate_size", "num_codebooks", "vocab_size", "shared_enrichment_layers", "vq_backbone_codebooks"] {
        a[k] = json!(num(&format!("audio_decoder.{k}"))?);
    }
    for (k, v) in [("decoder_type", json!("codebook_mtp_shared")), ("norm_eps", json!(1e-6)), ("rope_base", json!(real("audio_decoder.rope_base")?)), ("rotary_percent", json!(share("audio_decoder")?))] {
        a[k] = v;
    }
    if (real("text.rms_norm_eps")? - 1e-6).abs() > 1e-9 || (real("audio_decoder.norm_eps")? - 1e-6).abs() > 1e-9 {
        return Err("norms with an eps of another size".into());
    }
    Ok(json!({"model_type": "fish_omni", "text_config": t, "audio_decoder_config": a, "semantic_start_token_id": num("semantic_start_token_id")?, "semantic_end_token_id": num("semantic_end_token_id")?, "eos_token_id": num("eos_token_id")?}))
}

/// A file that audio.cpp's GGUF files keep in them whole (config.json, tokenizer.json ..).
pub fn inside(d: &crate::disk::Disk, path: &str, g: &Gguf, name: &str) -> Option<Vec<u8>> {
    let list = |k: &str| g.kv.get(&format!("audiocpp.embedded_files.{k}")).and_then(Value::as_array);
    let k = list("names")?.iter().position(|n| n.as_str() == Some(name))?;
    // (some files have them as strings)
    if let Some(all) = list("contents") {
        return all.get(k)?.as_str().map(|s| s.as_bytes().to_vec());
    }
    let from = list("offsets")?;
    let (at, len) = (*g.bytes_at.get("audiocpp.embedded_files.data")?, g.arrays.get("audiocpp.embedded_files.data")?.1);
    let a = from.get(k)?.as_u64()?;
    let b = from.get(k + 1).map_or(Some(len), Value::as_u64)?;
    if a > b || b > len { None } else { d.piece(path, at + a, b - a) }
}

/// Gemma's layers without a window turn as many of their dims as `rope_freqs` has ones for (1e30 for the others).
pub fn turned(d: &crate::disk::Disk, path: &str, g: &Gguf, c: &mut crate::network::Config) -> Out<()> {
    let Some(t) = g.tensor("rope_freqs.weight").filter(|t| g.str("general.architecture") == "gemma4" && t.ty == 0 && t.bytes() <= 1 << 20) else { return Ok(()) };
    let b = d.piece(path, g.data_at + t.offset, t.bytes()).ok_or("rope_freqs.weight: past the file's end")?;
    let f: Vec<f32> = b.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let n = f.iter().take_while(|x| **x == 1.0).count();
    if let Some(x) = f[n..].iter().find(|x| **x < 1e29) {
        return Err(format!("rope_freqs: {x}"));
    }
    c.gm.partial = n as f64 / f.len().max(1) as f64;
    Ok(())
}
