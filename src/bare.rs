//! What a language model is, by its weights: the names and shapes of its tensors say which one it is, and a model that is known needs no config.json and no tokenizer.json, which are the
//! same wherever it is published. What cannot be read off the weights (how long a text it takes, how many experts answer for a token, how Qwen4's n-gram table is cut) is a number of the
//! model's, kept here.

use std::collections::HashMap;

use serde_json::{Value, json};

use crate::disk::Disk;
use crate::model::{MUSE, TYPES};
use crate::tensors::{Tensor, Tensors};

/// What is known of such a model.
pub struct Bare {
    /// as its config.json would say it, the text model under `text_config`
    pub config: Value,
    /// what the network is read from, where that is another file's words (NemoChonk's params.json)
    pub params: Option<Value>,
    /// Why korat-llm cannot run it as it lies there
    pub lacks: Option<String>,
}

/// Tokens of Qwen3.5's vocabulary, and of the models' after it.
pub const QWEN35: u64 = 248070;
/// The rows of Muse Glimmer's table.
pub const MUSE_ROWS: u64 = 202048;

type All = HashMap<String, Tensor>;

/// Codes of four bits the engine multiplies as they are stored (engine/src/models/stored_forms.h): bitsandbytes' NF4; integers with a scale (and a zero point) a group, as Muse Glimmer's INT4
/// files, compressed-tensors, GPTQ and AWQ have them; NVFP4 (ModelOpt's and compressed-tensors'); AMD Quark's MXFP4. A type that is chosen in their place is made of them on loading.
const FOURS: [&str; 4] = ["nf4", PACKED, "nvfp4", "mxfp4"];
pub const PACKED: &str = "int4 (packed)";

/// The type most of the weights of a model's layers, or of the encoder of its pictures (`visual`), are stored in, by the names a front end has for them, and [`FOURS`] (None: cannot be told).
pub fn stored(h: &All, visual: bool) -> Option<&'static str> {
    let sees = |k: &str| k.contains("visual") || k.contains("vision_tower");
    let has = |end: &str| h.keys().any(|k| k.ends_with(end) && sees(k) == visual);
    if has(NF4) {
        return Some(FOURS[0]);
    }
    if has(".weight_scale_2") || has(".weight_global_scale") {
        return Some(FOURS[2]);
    }
    if has(".weight_packed") || has(".qweight") {
        return Some(PACKED);
    }
    // (NemoChonk's experts lie so too, among 16-bit layers a type can be chosen for: they have other names)
    if h.iter().any(|(k, v)| k.ends_with("_proj.weight_scale") && sees(k) == visual && v.dtype == "U8") {
        return Some(FOURS[3]);
    }
    let mut by: HashMap<&'static str, u64> = Default::default();
    for (k, v) in h {
        if !(k.contains("layers.") || visual && k.contains("blocks.")) || sees(k) != visual || v.shape.len() != 2 {
            continue;
        }
        let t = match v.dtype.as_str() {
            // (codes of fewer bits are turned into int8 as they are read)
            "I8" | "U8" => "int8",
            "F8_E4M3" => "fp8",
            "F16" => "fp16",
            "BF16" | "F32" => "bf16",
            _ => continue,
        };
        *by.entry(t).or_default() += v.shape.iter().fold(1, |n: u64, d| n.saturating_mul(*d));
    }
    by.into_iter().max_by_key(|(t, n)| (*n, *t)).map(|(t, _)| t)
}

/// What a matrix in bitsandbytes' NF4 has beside it (JSON: its shape, the values a scale).
const NF4: &str = "quant_state.bitsandbytes__nf4";

/// The prefixes a language model's tensors have in the wild (engine/src/llm/weights.cpp `canon`).
pub const PREFIXES: [&str; 5] = ["model.language_model.", "language_model.model.", "language_model.", "model.", ""];

/// What the weights of a Qwen with experts do not say: the model (width, layers, experts), its `model_type`, how many experts answer for a token, the longest text; of those with an n-gram
/// table (Qwen4's) the numbers its rows are counted by. As their makers' config.json files have it.
struct Mixture {
    size: (u64, usize, u64),
    kind: &'static str,
    per_token: u64,
    longest: u64,
    /// (ngram_vocab_size_base, make_ngram_vocab_size_divisible_by)
    ngrams: Option<(u64, u64)>,
}
const MIXTURES: [Mixture; 3] = [
    Mixture { size: (2048, 40, 256), kind: "qwen4_moe", per_token: 8, longest: 1 << 20, ngrams: Some((10_000_000, 512)) }, // Qwen4-35B-A3B
    Mixture { size: (2560, 48, 512), kind: "qwen4_exp", per_token: 10, longest: 262144, ngrams: Some((20_000_000, 128)) }, // Qwen3.8-Flash-Next
    Mixture { size: (2048, 48, 512), kind: "qwen3_next", per_token: 10, longest: 262144, ngrams: None },                    // Qwen3-Next-80B-A3B, Qwen3-Coder-Next
];

/// By a header's names and shapes, and the config.json that lies beside it (of this model, as far as can be told: with its width and layers). None: not one of the language models korat-llm runs.
pub fn known(d: &Disk, all: &Tensors, own: Option<Value>) -> Option<Bare> {
    // (a matrix of bitsandbytes' has its shape beside it)
    let packed = |k: &str| -> Option<Vec<u64>> { serde_json::from_slice::<Value>(&all.bytes(d, &format!("{k}.weight.{NF4}"))?).ok()?["shape"].as_array().map(|s| s.iter().filter_map(Value::as_u64).collect()) };
    let h = &all.all;
    let shape = |k: &str| -> Option<Vec<u64>> { all.shape(k).map(<[u64]>::to_vec) };
    if let Some(b) = chonk(&shape, h).or_else(|| muse(&shape, h, own.as_ref())) {
        return Some(b);
    }
    let pre = PREFIXES.iter().find(|p| h.contains_key(&format!("{p}embed_tokens.weight")))?;
    let has = |k: &str| h.contains_key(&format!("{pre}{k}"));
    let len = |k: &str| shape(&format!("{pre}{k}"))?.first().copied().filter(|n| *n > 0);
    // (rows of a matrix, however it is stored: torchao has another name for it)
    let rows = |k: &str| {
        let k = format!("{pre}{k}");
        if h.contains_key(&format!("{k}.weight.{NF4}")) { packed(&k) } else { shape(&format!("{k}.weight")).or_else(|| shape(&format!("{k}._weight_qdata"))) }.and_then(|s| s.first().copied()).filter(|n| *n > 0)
    };
    let four = h.keys().any(|k| k.ends_with(".attn_hyper_connection.hc_norm.weight"));
    let layer = |i: usize| has(&format!("layers.{i}.input_layernorm.weight")) || has(&format!("layers.{i}.attn_hyper_connection.hc_norm.weight"));
    let layers = (0..).take_while(|i| layer(*i)).count();
    let linear: Vec<bool> = (0..layers).map(|i| has(&format!("layers.{i}.linear_attn.norm.weight"))).collect();
    // (all of these have layers of linear attention among their layers; a text encoder may end anywhere: a model has the norm behind its last layer)
    let (first_linear, first_attn) = (linear.iter().position(|l| *l)?, linear.iter().position(|l| !*l)?);
    if !has("norm.weight") && !has("hyper_connection_mixer.hc_norm.weight") {
        return None;
    }
    let table = shape(&format!("{pre}embed_tokens.weight")).filter(|s| s.len() == 2)?;
    let (vocab, hidden) = (table[0], if four { table[1] } else { len("layers.0.input_layernorm.weight")? });
    let head = h.contains_key("lm_head.weight") || h.contains_key("lm_head._weight_qdata");
    // (the small ones have their table for a head, the others' text encoders have lost theirs)
    if !head && hidden > 2560 {
        return None;
    }
    if let Some(c) = own.filter(|c| of_this(c, hidden, layers)) {
        return Some(Bare { config: c, params: None, lacks: None });
    }
    let l = |k: &str| format!("layers.{first_linear}.linear_attn.{k}");
    let a = |k: &str| format!("layers.{first_attn}.self_attn.{k}");
    let next = has(&l("in_proj_qkvz.weight")) || has(&l("in_proj_ba.weight"));
    let experts = rows("layers.0.mlp.gate").or_else(|| rows(&format!("layers.{}.mlp.gate", layers - 1)));
    let head_dim = len(&a("q_norm.weight"))?;
    // (a head's query and its gate are one matrix, unless there is one more)
    let heads = rows(&a("q_proj"))? / head_dim / if has(&a("gate_proj.weight")) { 1 } else { 2 };
    // the linear attention: [q | k] of its key heads, [v] of its value heads (and [z], in another matrix or, in Qwen3-Next, behind them)
    let dv = len(&l("norm.weight"))?;
    let nv = if next { rows(&l("in_proj_ba"))? / 2 } else { rows(&l("in_proj_a"))? };
    let kernel = shape(&format!("{pre}{}", l("conv1d.weight")))?;
    // (the convolution runs over q, k and v)
    let nk = kernel.first()?.checked_sub(nv * dv)? / 2 / dv;
    let known = experts.and_then(|e| MIXTURES.iter().find(|m| m.size == (hidden, layers, e) && m.ngrams.is_some() == four && (four || next)));
    let model_type = match known {
        Some(m) => m.kind,
        None if four => "qwen4_moe",
        None if next => "qwen3_next",
        None if experts.is_some() => "qwen3_5_moe",
        None => "qwen3_5",
    };
    let mut t = json!({
        "model_type": if next { "qwen3_next".to_owned() } else { format!("{model_type}_text") },
        "vocab_size": vocab, "hidden_size": hidden, "num_hidden_layers": layers, "rms_norm_eps": 1e-6, "hidden_act": "silu",
        "num_attention_heads": heads, "num_key_value_heads": rows(&a("k_proj"))? / head_dim, "head_dim": head_dim,
        "layer_types": linear.iter().map(|l| if *l { "linear_attention" } else { "full_attention" }).collect::<Vec<_>>(),
        "linear_num_key_heads": nk, "linear_num_value_heads": nv, "linear_key_head_dim": dv, "linear_value_head_dim": dv, "linear_conv_kernel_dim": kernel.last()?,
        // (pictures count in three directions; Qwen3-Next reads texts alone)
        "rope_parameters": if next { json!({"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25}) } else { json!({"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]}) },
        "max_position_embeddings": known.map_or(262144, |m| m.longest), "tie_word_embeddings": !head,
        "mtp_num_hidden_layers": (0..).take_while(|i| ["input_layernorm", "attn_hyper_connection.hc_norm"].iter().any(|n| h.contains_key(&format!("mtp.layers.{i}.{n}.weight")))).count(),
        // (Qwen4's n-grams end at this one)
        "eos_token_id": if vocab >= QWEN35 { json!(248044) } else { json!([151645, 151643]) },
    });
    let mut lacks = None;
    let mut unknown = |what: String| lacks = Some(format!("{what} cannot be told from the weights, and it is no model Korat knows: put its config.json beside it, named like the file (NAME.config.json)"));
    if let Some(e) = experts {
        let of = |k: &str| (0..layers).find_map(|i| rows(&format!("layers.{i}.mlp.{k}")));
        // (all experts of a layer in one tensor [experts, 2 x width, hidden], or each by itself)
        let stacked = (0..layers).find_map(|i| ["gate_up_proj", "gate_up_proj.weight"].iter().find_map(|k| shape(&format!("{pre}layers.{i}.mlp.experts.{k}")))).filter(|s| s.len() == 3).map(|s| s[1] / 2);
        // (korat-llm's own store has them in files of another kind: as wide as the shared one in every model of these)
        let shared = of("shared_expert.gate_proj");
        t["num_experts"] = json!(e);
        t["moe_intermediate_size"] = json!(stacked.or_else(|| of("experts.0.gate_proj")).or(shared)?);
        t["shared_expert_intermediate_size"] = json!(shared.unwrap_or(0));
        // (Qwen3.5-35B-A3B and 122B-A10B have 256 experts and take 8, 397B-A17B 512 and 10)
        match known.map(|m| m.per_token).or(match e { 256 if !four => Some(8), 512 if !four => Some(10), _ => None }) {
            Some(n) => t["num_experts_per_tok"] = json!(n),
            None => unknown(format!("how many of its {e} experts answer for a token")),
        }
    } else {
        t["intermediate_size"] = json!(rows("layers.0.mlp.gate_proj")?);
    }
    if four {
        let hc = "layers.0.attn_hyper_connection.";
        t["output_gate_type"] = json!("sigmoid");
        t["hc_count"] = json!(len(&format!("{hc}hc_norm.weight"))? / hidden);
        t["hc_lowrank"] = json!(rows(&format!("{hc}input_mix_weight_down"))?);
        // (counted from 1)
        let ple: Vec<usize> = (0..layers).filter(|i| has(&format!("layers.{i}.ple.key_proj.weight"))).collect();
        if let Some(p) = ple.first().map(|i| format!("layers.{i}.ple.")) {
            t["ple_embed_dim"] = json!(shape(&format!("{pre}{p}key_proj.weight"))?.get(1)?);
            t["ple_conv_kernel_size"] = json!(shape(&format!("{pre}{p}conv1d.weight"))?.last()?);
            t["ngram_size"] = json!(3);
            t["heads_per_ngram"] = json!(len(&format!("{p}ple_embedding.ngram_heads_vocab_sizes")).map_or(8, |n| n / 2));
            match known.and_then(|m| m.ngrams) {
                Some((base, by)) => (t["ngram_vocab_size_base"], t["make_ngram_vocab_size_divisible_by"]) = (json!(base), json!(by)),
                None => unknown("how its n-gram table is cut".to_owned()),
            }
        }
        t["ple_layer_ids"] = json!(ple.iter().map(|i| i + 1).collect::<Vec<_>>());
        // (queries of several heads and a key of one, in one matrix)
        if let Some(d) = len(&a("indexer.k_layernorm.weight")) {
            t["indexer_head_dim"] = json!(d);
            t["indexer_n_heads"] = json!(rows(&a("indexer.index_qk_proj"))? / d - 1);
            t["indexer_kv_heads"] = json!(1);
            t["indexer_budget"] = json!(2048);
            t["indexer_compress_ratio"] = json!(4);
        }
    }
    let mut config = json!({"model_type": model_type, "text_config": t, "tie_word_embeddings": !head});
    if let Some(v) = tower(&shape, h).filter(|_| vocab >= QWEN35) {
        config["vision_config"] = v;
        for (k, id) in [("image_token_id", 248056), ("video_token_id", 248057), ("vision_start_token_id", 248053), ("vision_end_token_id", 248054)] {
            config[k] = json!(id);
        }
    }
    Some(Bare { config, params: None, lacks })
}

/// Whether a config.json beside weights of this width and so many layers is theirs.
fn of_this(c: &Value, hidden: u64, layers: usize) -> bool {
    if !TYPES.contains(&c["model_type"].as_str().unwrap_or("")) {
        return false;
    }
    let t = if c["text_config"].is_object() { &c["text_config"] } else { c };
    let same = |k: &str, n: u64| t[k].as_u64().is_none_or(|v| v == n);
    same("hidden_size", hidden) && same("num_hidden_layers", layers as u64)
}

/// Muse Glimmer 30B by its names: a gate a channel and four norms a layer, 52 of them. There is one of it, so all its numbers are known (1.5's config.json). The first one's weights look the
/// same; its pictures and videos are cut otherwise and its texts end earlier, so it wants its own config.json beside it.
fn muse(shape: &dyn Fn(&str) -> Option<Vec<u64>>, h: &All, own: Option<&Value>) -> Option<Bare> {
    let pre = PREFIXES.iter().find(|p| h.contains_key(&format!("{p}layers.51.pre_feedforward_layernorm.weight")))?;
    // (a matrix may be stored under other names than `.weight`)
    let has = |k: &str| h.keys().any(|x| x.strip_prefix(k).is_some_and(|r| r.starts_with('.')));
    if shape(&format!("{pre}norm.weight"))? != [6656] || h.contains_key(&format!("{pre}layers.52.input_layernorm.weight")) || !has(&format!("{pre}layers.0.self_attn.gate_proj")) || !has("lm_head") {
        return None;
    }
    let sees = h.keys().any(|k| k.ends_with("vision_tower.patch_embedder.patch_embedding.weight"));
    if let Some(c) = own.filter(|c| of_this(c, 6656, 52)) {
        return Some(Bare { config: c.clone(), params: None, lacks: None });
    }
    let full = |i: usize| i % 4 == 3;
    let mut c = json!({
        "model_type": MUSE,
        "text_config": {
            "model_type": "muse_glimmer_text", "vocab_size": MUSE_ROWS, "hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 52, "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
            "hidden_activation": "silu", "attention_bias": false, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87, "output_multiplier": 0.196_116_135_138_184_04, "final_logit_softcapping": 20.0,
            "sliding_window": 2048, "layer_types": (0..52).map(|i| if full(i) { "full_attention" } else { "sliding_attention" }).collect::<Vec<_>>(), "layer_rope_theta": (0..52).map(|i| if full(i) { 0.0 } else { 500_000.0 }).collect::<Vec<_>>(),
            "rope_parameters": {"rope_type": "default", "rope_theta": 500_000.0}, "max_position_embeddings": 1 << 20, "tie_word_embeddings": false, "eos_token_id": 200001,
        },
        "tie_word_embeddings": false,
    });
    if sees {
        let whole = |i: usize| full(i) || i == 49;
        for (k, v) in [("image_token_id", json!(200092)), ("video_token_id", json!(200091)), ("projector_hidden_size", json!(4096)), ("out_hidden_size", json!(6144)), ("projector_hidden_act", json!("gelu"))] {
            c[k] = v;
        }
        c["vision_config"] = json!({
            "model_type": "muse_glimmer_vision", "hidden_size": 1536, "num_hidden_layers": 50, "num_attention_heads": 16, "intermediate_size": 8960, "hidden_act": "gelu", "layer_norm_eps": 1e-5, "patch_size": 14, "patch_temporal": 2, "merge_size": 2,
            "pos_emb_height": 32, "pos_emb_width": 32, "max_position_embeddings": 1024, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "layer_types": (0..50).map(|i| if whole(i) { "full_attention" } else { "window_attention" }).collect::<Vec<_>>(), "use_ij_pos_encoding": true, "video_compression_ratio": 4,
        });
    }
    Some(Bare { config: c, params: None, lacks: None })
}

/// NemoChonk Nano 95B by the names Mistral gives its tensors: there is one of it, so all its numbers are known (its params.json).
fn chonk(shape: &dyn Fn(&str) -> Option<Vec<u64>>, h: &All) -> Option<Bare> {
    if !h.contains_key("layers.0.attention_connection.reader.read_logit") || shape("tok_embeddings.weight")? != [262144, 3072] || !h.contains_key("layers.71.ffn_norm.weight") {
        return None;
    }
    let pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    let dsa = |kv8: bool| json!({"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "norm_eps": 1e-6, "fp8_kv_cache": kv8});
    let mut p = json!({
        "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288, "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144, "max_position_embeddings": 1048576,
        "nope": "nope", "dsa": dsa(true), "hybrid_layer_pattern": pattern, "layer_naming_convention": "megatron", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
        "moe": {"num_experts": 512, "num_experts_per_tok": 10, "num_expert_groups": 1, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768,
                "expert_latent_rms_norm": true, "shortcut_moe_pos1": true, "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"},
        "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": null}, "num_householder": 3},
        "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": false, "retention": {"init": 0.999, "max_forget": 0.1}}},
    });
    if h.contains_key("mtp_linear.weight") {
        p["mtp"] = json!({"n_layers": 1, "depth": 3, "norm_strategy": "megatron", "dspark": null, "is_moe": true, "shortcut_moe": true, "dsa": dsa(false)});
    }
    if h.contains_key("vision_encoder.patch_conv.weight") {
        p["vision_encoder"] = json!({
            "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13, "intermediate_size": 6144, "num_hidden_layers": 30, "num_attention_heads": 16, "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2, "hidden_size": 2048, "num_channels": 3, "image_size": 1540, "max_image_size": 1540, "patch_size": 14, "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": true, "adapter_bias": false, "projector_gelu_tanh_approximate": true});
    }
    Some(Bare { config: crate::model::of_params(&p)?, params: Some(p), lacks: None })
}

/// The encoder of its pictures: Qwen3.5's `vision_config`.
fn tower(shape: &dyn Fn(&str) -> Option<Vec<u64>>, h: &All) -> Option<Value> {
    let pre = ["model.visual.", "visual."].into_iter().find(|p| h.contains_key(&format!("{p}patch_embed.proj.weight")))?;
    let at = |k: &str| shape(&format!("{pre}{k}"));
    let rows = |k: &str| at(&format!("{k}.weight")).or_else(|| at(&format!("{k}._weight_qdata"))).and_then(|s| s.first().copied());
    // [width, colours, steps, patch, patch]
    let patch = at("patch_embed.proj.weight").filter(|s| s.len() == 5)?;
    let depth = (0..).take_while(|i| h.contains_key(&format!("{pre}blocks.{i}.norm1.weight"))).count();
    Some(json!({
        "model_type": "qwen3_5", "hidden_size": patch[0], "depth": depth, "intermediate_size": rows("blocks.0.mlp.linear_fc1")?,
        // (heads of 72 in the encoder all large ones have, of 64 in the small ones')
        "num_heads": if patch[0] == 1152 { 16 } else { patch[0] / 64 },
        "patch_size": patch[4], "temporal_patch_size": patch[2], "spatial_merge_size": 2, "num_position_embeddings": rows("pos_embed").unwrap_or(2304), "deepstack_visual_indexes": [],
    }))
}
