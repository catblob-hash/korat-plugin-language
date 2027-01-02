//! A published config.json (or Mistral's params.json, chonk.rs) as the network it stands for. Keys and defaults are those of the makers' classes in transformers; what the engine has no kernels for
//! is an error that says so.

use serde_json::{Map, Value};

use crate::network::{Config, Form, Frames, Rope};

pub type Out<T> = Result<T, String>;

/// The kinds of numbers a file writes a field in: whole ones with a point too, never a text.
pub trait Field: Sized {
    fn of(v: &Value) -> Option<Self>;
}
impl Field for i64 {
    fn of(v: &Value) -> Option<i64> {
        // (kept in 32 bits: what is more than that is no size of a network. An n-gram table's rows are the exception, `long`)
        v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)).filter(|n| i32::try_from(*n).is_ok())
    }
}
impl Field for f64 {
    fn of(v: &Value) -> Option<f64> {
        v.as_f64()
    }
}
impl Field for f32 {
    fn of(v: &Value) -> Option<f32> {
        v.as_f64().map(|f| f as f32)
    }
}
impl Field for bool {
    fn of(v: &Value) -> Option<bool> {
        v.as_bool()
    }
}
impl Field for String {
    fn of(v: &Value) -> Option<String> {
        v.as_str().map(str::to_owned)
    }
}
impl<T: Field> Field for Vec<T> {
    fn of(v: &Value) -> Option<Vec<T>> {
        v.as_array()?.iter().map(T::of).collect()
    }
}

/// `j[k]`, which has to be there.
pub fn need<T: Field>(j: &Value, k: &str) -> Out<T> {
    let v = j.get(k).ok_or_else(|| format!("no {k}"))?;
    T::of(v).ok_or_else(|| format!("{k}: {}", short(v)))
}

/// `j[k]`, or `none` where it is not there or null.
pub fn or<T: Field>(j: &Value, k: &str, none: T) -> Out<T> {
    match j.get(k) {
        None | Some(Value::Null) => Ok(none),
        Some(v) => T::of(v).ok_or_else(|| format!("{k}: {}", short(v))),
    }
}

fn short(v: &Value) -> String {
    v.to_string().chars().take(80).collect()
}

fn text(j: &Value, k: &str, none: &str) -> Out<String> {
    or(j, k, none.to_owned())
}

/// `config.json`, its text part, or the whole where it has none.
pub fn text_part(top: &Value) -> &Value {
    top.get("text_config").unwrap_or(top)
}

pub fn load(top: &Value) -> Out<Config> {
    if crate::chonk::is_params(top) {
        return crate::chonk::load(top);
    }
    let t = text_part(top);
    let name = match t.get("model_type").filter(|v| !v.is_null()) {
        Some(_) => text(t, "model_type", "")?,
        None => text(top, "model_type", "")?,
    };
    let mut c = Config { name: name.clone(), ..Config::default() };
    let mt = name.as_str();
    match mt {
        "qwen3" => plain(t, &mut c)?,
        "gemma4_text" | "gemma4" | "gemma4_unified_text" | "gemma4_unified" => gemma(t, &mut c)?,
        "muse_glimmer_text" | "muse_glimmer" => muse(t, &mut c)?,
        _ => return delta(t, top, c),
    }
    ends(t, top, &mut c)?;
    Ok(c)
}

/// The models with Gated DeltaNet in most of their layers: Qwen3.5 to 3.8, Qwen4, Qwen3-Next.
fn delta(t: &Value, top: &Value, mut c: Config) -> Out<Config> {
    let mt = c.name.clone();
    c.form = if mt.starts_with("qwen4") {
        Form::Qwen4
    } else if mt.contains("moe") || mt == "fish_omni_text" {
        Form::Qwen35Moe
    } else if mt.starts_with("qwen3_next") {
        if or(t, "num_experts", 0i64)? > 0 { Form::Qwen35Moe } else { Form::Qwen35 }
    } else if mt.starts_with("qwen3_5") {
        Form::Qwen35
    } else {
        return Err(format!("unsupported model_type '{mt}'"));
    };
    c.hidden = need(t, "hidden_size")?;
    c.layers = need(t, "num_hidden_layers")?;
    c.vocab = need(t, "vocab_size")?;
    c.eps = or(t, "rms_norm_eps", 1e-6f64)? as f32;
    c.heads = need(t, "num_attention_heads")?;
    c.kv_heads = need(t, "num_key_value_heads")?;
    c.head_dim = or(t, "head_dim", 0i64)?;
    if t.get("head_dim").is_none_or(Value::is_null) {
        c.head_dim = c.hidden.checked_div(c.heads).ok_or("num_attention_heads: 0")?;
    }
    let mut partial = or(t, "partial_rotary_factor", 1.0f64)?;
    if let Some(rp) = t.get("rope_parameters").filter(|r| r.is_object()) {
        partial = or(rp, "partial_rotary_factor", partial)?;
        c.theta = or(rp, "rope_theta", c.theta)?;
        let r = &mut c.rope;
        r.kind = text(rp, "rope_type", &text(rp, "type", "default")?)?;
        if r.kind != "default" {
            // (YaRN to a million tokens, as Qwen's cards have it)
            r.context = or(rp, "original_max_position_embeddings", or(t, "max_position_embeddings", 262144.0f64)?)?;
            r.factor = or(rp, "factor", 1.0)?;
            yarn(rp, r)?;
        }
    } else {
        c.theta = or(t, "rope_theta", c.theta)?;
    }
    c.rot_dim = (c.head_dim as f64 * partial) as i64;
    axes(t, &mut c)?;
    if c.axes[0] <= 0 && c.rot_dim == 64 && mt.starts_with("qwen3_5") && top.get("vision_config").is_some() {
        c.axes = [11, 11, 10]; // (the official class's default)
    }
    let interval = or(t, "full_attention_interval", 4i64)?;
    c.linear = match t.get("layer_types").and_then(Value::as_array) {
        Some(l) => l.iter().map(|k| k.as_str().map(|k| k == "linear_attention").ok_or_else(|| format!("layer type {k}"))).collect::<Out<_>>()?,
        None if interval == 0 => return Err("full_attention_interval: 0".into()),
        None => (0..counted(c.layers)?).map(|i| (i + 1) % interval != 0).collect(),
    };
    if c.linear.len() as i64 != c.layers {
        return Err(format!("layer_types has {} entries for {} layers", c.linear.len(), c.layers));
    }
    c.nk = or(t, "linear_num_key_heads", 16)?;
    c.nv = or(t, "linear_num_value_heads", 32)?;
    c.dk = or(t, "linear_key_head_dim", 128)?;
    c.dv = or(t, "linear_value_head_dim", 128)?;
    c.conv = or(t, "linear_conv_kernel_dim", 4)?;
    let act = text(t, "hidden_act", "silu")?;
    match text(t, "output_gate_type", &act)?.as_str() {
        "sigmoid" => c.sigmoid = true,
        "silu" | "swish" => {}
        g => return Err(format!("unsupported output_gate_type {g}")),
    }
    if act != "silu" {
        return Err(format!("unsupported hidden_act {act}"));
    }
    c.ffn = or(t, "intermediate_size", 0)?;
    if c.form != Form::Qwen35 {
        c.experts = need(t, "num_experts")?;
        c.topk = need(t, "num_experts_per_tok")?;
        c.moe_ffn = need(t, "moe_intermediate_size")?;
        c.shared_ffn = or(t, "shared_expert_intermediate_size", 0)?;
        c.norm_topk = or(t, "norm_topk_prob", true)?;
        if t.get("mlp_only_layers").is_some_and(|l| !empty(l)) {
            return Err("mlp_only_layers not supported".into());
        }
    }
    if c.form == Form::Qwen4 {
        c.hc = or(t, "hc_count", 4)?;
        c.hc_rank = or(t, "hc_lowrank", 320)?;
        c.ple_layers = or(t, "ple_layer_ids", Vec::<i64>::new())?.into_iter().map(|id| id - 1).collect();
        c.ple_dim = or(t, "ple_embed_dim", c.hidden)?;
        c.ple_conv = or(t, "ple_conv_kernel_size", 4)?;
        c.ngram = or(t, "ngram_size", 3)?;
        c.heads_per_ngram = or(t, "heads_per_ngram", 8)?;
        c.ngram_base = match t.get("ngram_vocab_size_base").filter(|v| !v.is_null()) {
            None => 20_000_000,
            Some(v) => v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)).ok_or_else(|| format!("ngram_vocab_size_base: {}", short(v)))?,
        };
        c.ngram_div = or(t, "make_ngram_vocab_size_divisible_by", 128)?;
        c.seed = or(t, "seed", 1234)?;
        c.ple_eos = or(t, "ple_eos_token_id", -1)?; // (a GGUF file's, whose `ends` are the tokenizer's)
        c.idx_heads = or(t, "indexer_n_heads", 0)?;
        c.idx_dim = or(t, "indexer_head_dim", 0)?;
        c.idx_budget = or(t, "indexer_budget", 0)?;
        c.idx_ratio = or(t, "indexer_compress_ratio", 0)?;
        if c.idx_heads > 0 && or(t, "indexer_kv_heads", 1i64)? != 1 {
            return Err("QSA needs indexer_kv_heads = 1".into());
        }
    }
    ends(t, top, &mut c)?;
    c.next_layers = or(t, "mtp_num_hidden_layers", 0)?;
    if text(top, "model_type", "")? == "fish_omni" {
        frames(top, &mut c)?;
    }
    Ok(c)
}

fn empty(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Array(l) => l.is_empty(),
        Value::Object(o) => o.is_empty(),
        _ => false,
    }
}

/// A number of layers there can be: lists are made that long.
fn counted(layers: i64) -> Out<i64> {
    if (0..=4096).contains(&layers) { Ok(layers) } else { Err(format!("{layers} layers")) }
}

fn yarn(from: &Value, r: &mut Rope) -> Out<()> {
    r.beta_fast = or(from, "beta_fast", 32.0)?;
    r.beta_slow = or(from, "beta_slow", 1.0)?;
    r.attention = or(from, "attention_factor", 0.0)?;
    r.mscale = or(from, "mscale", 0.0)?;
    r.mscale_all = or(from, "mscale_all_dim", 0.0)?;
    r.truncate = or(from, "truncate", true)?;
    Ok(())
}

/// M-RoPE: how many of a head's frequencies go to the time, the row and the column of a token.
fn axes(t: &Value, c: &mut Config) -> Out<()> {
    for k in ["rope_parameters", "rope_scaling"] {
        if let Some(l) = t.get(k).and_then(|r| r.get("mrope_section")).filter(|l| l.is_array()) {
            let v = Vec::<i64>::of(l).ok_or("mrope_section")?;
            if v.len() != 3 || v.iter().sum::<i64>() != c.rot_dim / 2 {
                return Err(format!("mrope_section of {} parts for {} frequencies", v.len(), c.rot_dim / 2));
            }
            c.axes = [v[0], v[1], v[2]];
            return Ok(());
        }
    }
    Ok(())
}

fn ends(t: &Value, top: &Value, c: &mut Config) -> Out<()> {
    let e = t.get("eos_token_id").or_else(|| top.get("eos_token_id"));
    match e {
        Some(v) if v.is_number() => c.ends.push(i64::of(v).ok_or("eos_token_id")?),
        Some(Value::Array(l)) => c.ends = l.iter().map(|v| i64::of(v).ok_or_else(|| "eos_token_id".to_owned())).collect::<Out<_>>()?,
        _ => {}
    }
    c.tied = or(t, "tie_word_embeddings", or(top, "tie_word_embeddings", false)?)?;
    Ok(())
}

/// Qwen3: attention and SwiGLU in every layer, RoPE over the whole head.
fn plain(t: &Value, c: &mut Config) -> Out<()> {
    c.form = Form::Qwen3;
    c.hidden = need(t, "hidden_size")?;
    c.layers = need(t, "num_hidden_layers")?;
    c.vocab = need(t, "vocab_size")?;
    c.eps = or(t, "rms_norm_eps", 1e-6f64)? as f32;
    c.heads = need(t, "num_attention_heads")?;
    c.kv_heads = or(t, "num_key_value_heads", c.heads)?;
    c.head_dim = or(t, "head_dim", 128)?;
    c.rot_dim = c.head_dim;
    c.linear = vec![false; counted(c.layers)? as usize];
    c.ffn = need(t, "intermediate_size")?;
    let act = text(t, "hidden_act", "silu")?;
    if act != "silu" {
        return Err(format!("unsupported hidden_act {act}"));
    }
    c.qk_norm = true;
    if or(t, "attention_bias", false)? || or(t, "use_sliding_window", false)? {
        return Err("attention_bias, use_sliding_window".into());
    }
    if let Some(l) = t.get("layer_types").and_then(Value::as_array).into_iter().flatten().find(|l| *l != "full_attention") {
        return Err(format!("layer type {l}"));
    }
    // (rope_parameters: transformers 5, else rope_theta and rope_scaling)
    let none = Value::Object(Map::new());
    let rs = ["rope_scaling", "rope_parameters"].iter().find_map(|k| t.get(*k).filter(|v| v.is_object())).unwrap_or(&none);
    if let Some((k, _)) = rs.as_object().into_iter().flatten().find(|(_, v)| v.is_object()) {
        return Err(format!("RoPE parameters by layer type ({k})"));
    }
    c.theta = or(rs, "rope_theta", or(t, "rope_theta", 10000.0)?)?;
    let r = &mut c.rope;
    r.kind = text(rs, "rope_type", &text(rs, "type", "default")?)?;
    if or(rs, "partial_rotary_factor", or(t, "partial_rotary_factor", 1.0f64)?)? != 1.0 {
        return Err("partial_rotary_factor".into());
    }
    let ctx = or(t, "max_position_embeddings", 32768.0f64)?;
    r.context = or(t, "original_max_position_embeddings", or(rs, "original_max_position_embeddings", ctx)?)?;
    r.factor = or(rs, "factor", ctx / r.context)?;
    r.low = or(rs, "low_freq_factor", 1.0)?;
    r.high = or(rs, "high_freq_factor", 4.0)?;
    yarn(rs, r)?;
    if r.kind == "factors" {
        r.by = need(rs, "factors")?;
    }
    Ok(())
}

/// RoPE of a layer type of Gemma's: `rope_parameters[type]`; its scaling, its base, the share of a head it turns.
fn rope_of(t: &Value, kind: &str, local: bool) -> Out<(Rope, f64, f64)> {
    let none = Value::Object(Map::new());
    let p = t.get("rope_parameters").and_then(|r| r.get(kind)).filter(|p| p.is_object()).unwrap_or(&none);
    let r = Rope { kind: text(p, "rope_type", "default")?, factor: or(p, "factor", 1.0)?, ..Rope::default() };
    let theta = or(p, "rope_theta", or(t, if local { "rope_local_base_freq" } else { "rope_theta" }, if local { 1e4 } else { 1e6 })?)?;
    Ok((r, theta, or(p, "partial_rotary_factor", 1.0)?))
}

/// Layers by their `layer_types`: true where one has a window.
fn windows(l: &[Value]) -> Out<Vec<bool>> {
    l.iter()
        .map(|k| match k.as_str() {
            Some("sliding_attention") => Ok(true),
            Some("full_attention") => Ok(false),
            _ => Err(format!("layer type {k}")),
        })
        .collect()
}

fn gemma(t: &Value, c: &mut Config) -> Out<()> {
    c.form = Form::Gemma4;
    c.hidden = need(t, "hidden_size")?;
    c.layers = need(t, "num_hidden_layers")?;
    c.vocab = or(t, "vocab_size", 262144)?;
    c.eps = or(t, "rms_norm_eps", 1e-6f64)? as f32;
    c.heads = or(t, "num_attention_heads", 8)?;
    c.kv_heads = or(t, "num_key_value_heads", 4)?;
    c.head_dim = or(t, "head_dim", 256)?;
    c.rot_dim = c.head_dim;
    c.ffn = need(t, "intermediate_size")?;
    c.window = or(t, "sliding_window", 512)?;
    let layers = counted(c.layers)?;
    c.linear = vec![false; layers as usize];
    c.qk_norm = true;
    let act = text(t, "hidden_activation", "gelu_pytorch_tanh")?;
    if act != "gelu_pytorch_tanh" {
        return Err(format!("unsupported hidden_activation {act}"));
    }
    if or(t, "attention_bias", false)? {
        return Err("attention_bias".into());
    }
    if t.get("attn_logit_softcapping").is_some_and(|v| !v.is_null()) {
        return Err("attn_logit_softcapping".into());
    }
    c.windowed = match t.get("layer_types").and_then(Value::as_array) {
        Some(l) => windows(l)?,
        None => {
            let n = or(t, "sliding_window_pattern", 6i64)?;
            if n == 0 {
                return Err("sliding_window_pattern: 0".into());
            }
            (0..layers).map(|l| (l + 1) % n != 0).collect()
        }
    };
    if c.windowed.len() as i64 != layers {
        return Err(format!("layer_types has {} entries for {layers} layers", c.windowed.len()));
    }
    // (the official class forces it)
    *c.windowed.last_mut().ok_or("no layers")? = false;
    let (local, theta_local, partial) = rope_of(t, "sliding_attention", true)?;
    if partial != 1.0 || local.kind == "proportional" {
        return Err("partial RoPE of the windowed layers".into());
    }
    let g = &mut c.gm;
    (g.local, g.theta_local) = (local, theta_local);
    (c.rope, c.theta, g.partial) = rope_of(t, "full_attention", false)?;
    if t.get("rope_parameters").is_none() {
        (c.rope.kind, g.partial) = ("proportional".into(), 0.25);
    }
    g.cap = or(t, "final_logit_softcapping", 0.0f64)? as f32;
    g.scale = 1.0;
    g.full_dim = or(t, "global_head_dim", 512)?;
    g.same_kv = or(t, "attention_k_eq_v", false)?;
    g.full_kv = if g.same_kv { or(t, "num_global_key_value_heads", c.kv_heads)? } else { c.kv_heads };
    if let Some(by) = t.get("per_layer_config").and_then(Value::as_object) {
        // (as newer transformers write it: by layer, what differs from the above)
        let none = Value::Object(Map::new());
        let mut n = 0;
        for (l, windowed) in c.windowed.iter().enumerate() {
            let e = by.get(&l.to_string()).unwrap_or(&none);
            let (d, kv) = (or(e, "head_dim", c.head_dim)?, or(e, "num_key_value_heads", c.kv_heads)?);
            if if *windowed { d != c.head_dim || kv != c.kv_heads } else { n > 0 && (d != g.full_dim || kv != g.full_kv) } {
                return Err(format!("layer {l} has heads of its own"));
            }
            if !windowed {
                (g.full_dim, g.full_kv) = (d, kv);
                n += 1;
            }
        }
    }
    (g.value_norm, g.scalar) = (true, true);
    if or(t, "num_kv_shared_layers", 0i64)? != 0 || !c.name.contains("unified") && or(t, "hidden_size_per_layer_input", 256i64)? != 0 {
        return Err("layers that share K / V, per-layer embeddings".into());
    }
    if or(t, "enable_moe_block", false)? {
        return Err("a Gemma with experts".into());
    }
    if t.get("use_bidirectional_attention").and_then(Value::as_str) == Some("all") {
        return Err("attention both ways over the whole text".into());
    }
    Ok(())
}

/// Muse Glimmer 1 and 1.5 (keys and defaults as transformers' MuseGlimmerTextConfig has them).
fn muse(t: &Value, c: &mut Config) -> Out<()> {
    c.form = Form::Muse;
    c.hidden = need(t, "hidden_size")?;
    c.layers = need(t, "num_hidden_layers")?;
    c.vocab = need(t, "vocab_size")?;
    c.eps = or(t, "rms_norm_eps", 1e-5f64)? as f32;
    c.heads = need(t, "num_attention_heads")?;
    c.kv_heads = or(t, "num_key_value_heads", c.heads)?;
    c.head_dim = or(t, "head_dim", c.hidden.checked_div(c.heads).ok_or("num_attention_heads: 0")?)?;
    c.rot_dim = c.head_dim;
    let layers = counted(c.layers)? as usize;
    c.linear = vec![false; layers];
    c.ffn = need(t, "intermediate_size")?;
    c.qk_norm = true;
    let act = text(t, "hidden_activation", &text(t, "hidden_act", "silu")?)?;
    if act != "silu" {
        return Err(format!("unsupported hidden_activation {act}"));
    }
    if or(t, "attention_bias", false)? {
        return Err("attention_bias".into());
    }
    c.window = or(t, "sliding_window", 2048)?;
    c.windowed = match t.get("layer_types").and_then(Value::as_array) {
        Some(l) if l.len() < layers => return Err(format!("layer_types has {} entries for {layers} layers", l.len())),
        Some(l) => windows(&l[..layers])?,
        // (where the file says nothing)
        None => (0..layers).map(|l| (layers - 1 - l) % 4 != 0).collect(),
    };
    if c.window == 0 {
        c.windowed = vec![false; layers];
    }
    // a base a layer, 0: no positions there
    let none = Value::Object(Map::new());
    let rp = t.get("rope_parameters").filter(|r| r.is_object()).unwrap_or(&none);
    let kind = text(rp, "rope_type", "default")?;
    if kind != "default" {
        return Err(format!("RoPE {kind}"));
    }
    c.theta = or(rp, "rope_theta", or(t, "rope_theta", 500_000.0)?)?;
    c.ms.theta = [c.theta, 0.0];
    if let Some(l) = t.get("layer_rope_theta").and_then(Value::as_array) {
        let mut seen = [false; 2];
        for (i, windowed) in c.windowed.iter().enumerate() {
            let v = l.get(i).and_then(Value::as_f64).ok_or("layer_rope_theta")?;
            let k = usize::from(!windowed);
            if seen[k] && v != c.ms.theta[k] {
                return Err("layers of one kind with positions of different bases".into());
            }
            (c.ms.theta[k], seen[k]) = (v, true);
        }
    }
    c.ms.query = or(t, "qk_scale_factor", 3.87f32)?;
    c.ms.post_eps = or(t, "post_norm_eps", 1e-8f64)? as f32;
    c.ms.out = or(t, "output_multiplier", 1.0f64)? as f32;
    c.gm.cap = or(t, "final_logit_softcapping", 0.0f64)? as f32;
    Ok(())
}

/// Fish Audio Drama 3's audio decoder.
fn frames(top: &Value, c: &mut Config) -> Out<()> {
    const BOOKS: i64 = 10;
    let a = top.get("audio_decoder_config").ok_or("no audio_decoder_config")?;
    for (k, v) in [("decoder_type", "codebook_mtp_shared".into()), ("rotary_interleaved", true.into()), ("attention_output_gate", true.into()), ("layernorm_zero_centered_gamma", true.into()), ("use_moe", Value::from(false)),
        ("mtp_use_swa", false.into()), ("attention_qkv_bias", false.into()), ("attention_o_bias", false.into())] {
        if let Some(x) = a.get(k).filter(|x| **x != v) {
            return Err(format!("audio_decoder_config.{k} = {x}"));
        }
    }
    if top.get("audio_encoder_config").is_some_and(|v| !v.is_null()) {
        return Err("a model with an audio encoder".into());
    }
    let first: i64 = need(top, "semantic_start_token_id")?;
    let f = Frames {
        on: true, codes: need(a, "vocab_size")?, shared: need(a, "shared_enrichment_layers")?, fed: or(a, "vq_backbone_codebooks", 1)?, ffn: need(a, "intermediate_size")?, eps: or(a, "norm_eps", 1e-6f64)? as f32,
        theta: or(a, "rope_base", 1e7)?, first, end: need(top, "eos_token_id")?, line: 0,
    };
    // (<|audio_separator|>, two behind the last <|semantic:..|>)
    let line = if first + f.codes + 1 < c.vocab { first + f.codes + 1 } else { -1 };
    if need::<i64>(a, "num_codebooks")? != BOOKS || f.codes != 4096 || !(0..=1).contains(&f.fed) || f.shared < 1 {
        return Err(format!("an audio decoder of {} books of {}", a["num_codebooks"], f.codes));
    }
    let same = |k: &str, n: i64| need::<i64>(a, k).map(|v| v == n);
    if !same("dim", c.hidden)? || !same("n_head", c.heads)? || !same("n_local_heads", c.kv_heads)? || !same("head_dim", c.head_dim)? || (c.head_dim as f64 * or(a, "rotary_percent", 0.25f64)?) as i64 != c.rot_dim {
        return Err("an audio decoder of another shape than the language model's attention".into());
    }
    if need::<i64>(top, "semantic_end_token_id")? != first + f.codes - 1 {
        return Err(format!("the semantic tokens are not {}", f.codes));
    }
    c.frames = Frames { line, ..f };
    Ok(())
}
