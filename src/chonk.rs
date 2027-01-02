//! NemoChonk (Mistral 5 Nano): Mistral's params.json as the network it stands for. The file counts sublayers (`hybrid_layer_pattern`: M a Gated DeltaProduct, * sparse attention, E experts,
//! - a dense feed-forward); a layer of the engine is a mixer with the feed-forward behind it, if one follows.

use serde_json::{Value, json};

use crate::config::{Out, need, or};
use crate::from_gguf::Meta;
use crate::network::{ATTENTION, Chonk, Config, EXPERTS, Form, MLP, SCAN};

pub fn is_params(top: &Value) -> bool {
    top.get("hybrid_layer_pattern").is_some() && top.get("gdp").is_some_and(Value::is_object)
}

fn part<'a>(j: &'a Value, k: &str) -> Out<&'a Value> {
    j.get(k).ok_or_else(|| format!("no {k}"))
}

pub fn load(top: &Value) -> Out<Config> {
    let no = |ok: bool, what: &str| if ok { Ok(()) } else { Err(format!("{what}: not a NemoChonk this engine runs")) };
    let says = |j: &Value, k: &str, none: &str| or(j, k, none.to_owned());
    let (g, m, w, d) = (part(top, "gdp")?, part(top, "moe")?, part(part(top, "residual")?, "wide_residual")?, part(top, "dsa")?);
    let mut c = Config { name: "nemochonk".into(), form: Form::Qwen3, ..Config::default() };
    let mut k = Chonk::default();
    c.hidden = need(top, "dim")?;
    c.vocab = need(top, "vocab_size")?;
    c.eps = or(top, "norm_eps", 1e-5f32)?;
    c.heads = need(top, "n_heads")?;
    c.kv_heads = or(top, "n_kv_heads", 1)?;
    c.head_dim = or(top, "head_dim", 256)?;
    c.rot_dim = c.head_dim;
    c.ffn = need(top, "hidden_dim")?;
    no(c.heads == 16 && c.kv_heads == 1 && c.head_dim == 256, "attention other than 16 heads of 256 on one of keys and values")?;
    no(says(top, "nope", "nope")? == "nope", "positions in the attention")?;
    no(c.hidden % 1024 == 0 && c.hidden <= 6144, "dim")?;
    no(says(top, "ffn_type", "squared_relu")? == "squared_relu", "ffn_type")?;
    no(says(top, "layer_naming_convention", "megatron")? == "megatron", "layer_naming_convention")?;
    k.cap = or(top, "squared_relu_tanh_clamp_scale", 16.0f32)?;
    c.pattern = need(top, "hybrid_layer_pattern")?;
    for ch in c.pattern.chars() {
        match (ch, k.parts.last_mut()) {
            ('M', _) => k.parts.push(SCAN),
            ('*', _) => k.parts.push(ATTENTION),
            ('E' | '-', Some(p)) if *p & (MLP | EXPERTS) == 0 => *p |= if ch == 'E' { EXPERTS } else { MLP },
            _ => no(false, "hybrid_layer_pattern")?,
        }
    }
    let n = c.pattern.len() as i64;
    no(!k.parts.is_empty() && n == or(top, "n_layers", n)?, "hybrid_layer_pattern")?;
    c.layers = k.parts.len() as i64;
    // the delta product
    k.heads = need(g, "n_qk_heads")?;
    let is = |k: &str, none: i64, n: i64| or(g, k, none).map(|v| v == n);
    no(is("n_v_heads", k.heads, k.heads)? && is("qk_head_dim", 128, 128)? && is("v_head_dim", 64, 64)? && is("conv_kernel_size", 4, 4)? && is("num_householder", 3, 3)?, "gdp: heads other than keys of 128, values of 64, three updates")?;
    no(says(g, "output_gate", "mamba2")? == "mamba2", "gdp.output_gate")?;
    if let Some(e) = g.get("decay").filter(|e| e.is_object()) {
        no(says(e, "activation", "softplus")? == "softplus", "gdp.decay")?;
        k.floor = or(e, "lower_bound", 0.0f32)?;
    }
    // the residual
    k.streams = or(w, "num_residuals", 3)?;
    no((1..=4).contains(&k.streams) && !or(w, "wide_embedding", false)?, "residual")?;
    k.forget = w.get("retention").filter(|r| r.is_object()).map_or(Ok(0.0), |r| or(r, "max_forget", 0.1f32))?;
    // the attention's choice of keys
    k.best = need(d, "topk")?;
    k.index_eps = or(d, "norm_eps", 1e-6f32)?;
    k.kv8 = or(d, "fp8_kv_cache", false)?;
    no(or(d, "n_heads", 4i64)? == 4 && or(d, "head_dim", 128i64)? == 128 && or(d, "rope_head_dim", 0i64)? == 0 && !or(d, "ssmax_scaling", false)?, "dsa")?;
    no((16..=2048).contains(&k.best) && k.best % 16 == 0, "dsa.topk")?;
    if let Some(t) = d.get("sharing").and_then(Value::as_str) {
        // (which sublayers have an indexer: every attention)
        let mut of = t.split(',');
        for ch in c.pattern.chars() {
            no((of.next() == Some("full")) == (ch == '*'), "dsa.sharing: attention without an indexer of its own")?;
        }
    }
    // the experts
    c.experts = need(m, "num_experts")?;
    c.topk = need(m, "num_experts_per_tok")?;
    c.moe_ffn = need(m, "expert_hidden_dim")?;
    k.latent = or(m, "expert_latent_dim", 0)?;
    c.shared_experts = or(m, "num_shared_experts", 1)?;
    c.shared_ffn = c.shared_experts * c.moe_ffn;
    c.route_scale = or(m, "routed_scale", 1.0f32)?;
    k.shortcut = or(m, "shortcut_moe_pos1", false)?;
    no(or(m, "num_expert_groups", 1i64)? == 1 && k.latent > 0 && or(m, "expert_latent_rms_norm", true)? && c.shared_experts >= 1, "moe")?;
    no(says(m, "renorm_strategy", "")? == "NORMALIZED_SIGMOID" && says(m, "router_bias_space", "score")? == "score", "moe: the router")?;
    no(k.shortcut, "moe without shortcut_moe_pos1")?;
    // the next-token layer: attention and experts, its residual a plain one (a head of another kind is left out)
    (k.next_kv8, k.next_shortcut) = (false, true);
    if let Some(t) = top.get("mtp").filter(|t| t.as_object().is_some_and(|o| !o.is_empty())) {
        let own = t.get("dsa").filter(|d| d.is_object());
        if or(t, "n_layers", 0i64)? == 1 && or(t, "is_moe", false)? && says(t, "norm_strategy", "")? == "megatron" && t.get("dspark").is_none_or(Value::is_null) {
            if let Some(d) = own.filter(|d| or(d, "topk", 0i64) == Ok(k.best)) {
                k.drafts = or(t, "depth", 3)?;
                k.next_kv8 = or(d, "fp8_kv_cache", false)?;
                k.next_shortcut = or(t, "shortcut_moe", false)?;
            }
        }
    }
    c.linear = k.parts.iter().map(|p| p & SCAN != 0).collect();
    k.experts_at = k.parts.iter().enumerate().filter(|(_, p)| **p & EXPERTS != 0).map(|(l, _)| l as i64).collect();
    if k.drafts != 0 {
        k.experts_at.push(c.layers);
    }
    if k.experts_at.is_empty() {
        c.experts = 0;
    }
    (c.nk, c.nv, c.dk, c.dv) = (k.heads, k.heads, 128, 64);
    c.tied = or(top, "tied_embeddings", false)?;
    c.ends = vec![or(top, "eos_id", 2)?];
    c.next_layers = i64::from(k.drafts != 0);
    c.chonk = Some(k);
    Ok(c)
}

/// The params.json a GGUF file's metadata stand for. (What they do not say is as published: the clamp, how much a stream may forget, K / V in fp8, three tokens guessed.)
pub fn params_of(m: &Meta) -> Out<Value> {
    let (num, real, list) = (|k: &str| m.num(&format!("nemochonk.{k}")), |k: &str| m.real(&format!("nemochonk.{k}")), |k: &str| m.list(&format!("nemochonk.{k}")));
    let said = |k: &str, none: &str| m.text(&format!("nemochonk.{k}")).unwrap_or_else(|| none.to_owned());
    let layers = num("block_count")? - m.num_or("nemochonk.nextn_predict_layers", 0)?;
    let (kv, ffn, ex) = (list("attention.head_count_kv")?, list("feed_forward_length")?, list("expert_feed_forward_length")?);
    if (kv.len().min(ffn.len()).min(ex.len()) as i64) < layers || layers < 0 {
        return Err(format!("lists of {}, {}, {} for {layers} layers", kv.len(), ffn.len(), ex.len()));
    }
    let mut pattern = String::new();
    for l in 0..layers as usize {
        pattern.push(if kv[l] != 0 { '*' } else { 'M' });
        if ex[l] != 0 || ffn[l] != 0 {
            pattern.push(if ex[l] != 0 { 'E' } else { '-' });
        }
    }
    if said("expert_gating_func", "2") != "2" || said("expert_weights_norm", "true") != "true" {
        return Err("another router than normalised sigmoids".into());
    }
    let most = |l: &[i64]| l.iter().copied().max().unwrap_or(0);
    let hv = num("ssm.time_step_rank")?;
    let dsa = |kv8: bool| -> Out<Value> {
        Ok(json!({"topk": num("attention.indexer.top_k")?, "n_heads": num("attention.indexer.head_count")?, "head_dim": num("attention.indexer.key_length")?, "norm_eps": real("attention.layer_norm_epsilon")?, "fp8_indexer": true, "fp8_kv_cache": kv8}))
    };
    let mut gdp = json!({"n_qk_heads": num("ssm.group_count")?, "n_v_heads": hv, "qk_head_dim": num("ssm.state_size")?, "v_head_dim": num("ssm.inner_size")? / hv.max(1), "conv_kernel_size": num("ssm.conv_kernel")?, "num_householder": 3});
    if m.has("nemochonk.ssm.decay_min") {
        gdp["decay"] = json!({"activation": "softplus", "lower_bound": real("ssm.decay_min")?});
    }
    Ok(json!({
        "dim": num("embedding_length")?, "n_layers": pattern.len(), "head_dim": num("attention.key_length")?, "hidden_dim": most(&ffn).max(1), "n_heads": num("attention.head_count")?, "n_kv_heads": most(&kv),
        "norm_eps": real("attention.layer_norm_rms_epsilon")?, "vocab_size": m.rows("token_embd.weight")?, "max_position_embeddings": num("context_length")?, "hybrid_layer_pattern": pattern, "gdp": gdp, "dsa": dsa(true)?,
        "moe": {"num_experts": num("expert_count")?, "num_experts_per_tok": num("expert_used_count")?, "expert_hidden_dim": most(&ex), "expert_latent_dim": num("moe_latent_size")?, "num_shared_experts": num("expert_shared_count")?,
                "routed_scale": real("expert_weights_scale")?, "shortcut_moe_pos1": true, "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": said("router_bias_space", "score")},
        "residual": {"wide_residual": {"num_residuals": num("hyper_connection.count")?, "retention": {"max_forget": 0.1}}},
        "tied_embeddings": !m.has_tensor("output.weight"), "eos_id": m.num_or("tokenizer.ggml.eos_token_id", 2)?,
        "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "norm_strategy": "megatron", "shortcut_moe": true, "dsa": dsa(false)?},
    }))
}
