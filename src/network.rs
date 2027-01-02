//! What a language model is, in the engine's words (engine/src/llm/network.h): the layers, their parts and their numbers. [`Config`] has them as the engine keeps them, [`Config::says`] writes
//! what differs from an empty one.

use serde_json::{Map, Value, json};

/// How a layer's parts go together, by the name of the first model that had it.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Form {
    #[default]
    Qwen35,
    Qwen35Moe,
    Qwen4,
    Qwen3,
    Gemma4,
    Muse,
}

impl Form {
    pub fn name(self) -> &'static str {
        match self {
            Form::Qwen35 => "qwen3_5",
            Form::Qwen35Moe => "qwen3_5_moe",
            Form::Qwen4 => "qwen4",
            Form::Qwen3 => "qwen3",
            Form::Gemma4 => "gemma4",
            Form::Muse => "muse",
        }
    }
}

/// RoPE's scaling.
#[derive(Clone, Debug, PartialEq)]
pub struct Rope {
    pub kind: String,
    pub factor: f64,
    pub context: f64,
    pub low: f64,
    pub high: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub attention: f64,
    pub mscale: f64,
    pub mscale_all: f64,
    pub truncate: bool,
    /// what each frequency is divided by
    pub by: Vec<f32>,
}
impl Default for Rope {
    fn default() -> Self {
        Rope { kind: "default".into(), factor: 1.0, context: 0.0, low: 1.0, high: 4.0, beta_fast: 32.0, beta_slow: 1.0, attention: 0.0, mscale: 0.0, mscale_all: 0.0, truncate: true, by: Vec::new() }
    }
}

/// Fields of config.h's `Config` by its names; what a default is, the engine has the same.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub form: Form,
    pub name: String,
    pub pattern: String,
    pub hidden: i64,
    pub layers: i64,
    pub vocab: i64,
    pub eps: f32,
    pub ends: Vec<i64>,
    pub tied: bool,
    pub next_layers: i64,
    // attention
    pub heads: i64,
    pub kv_heads: i64,
    pub head_dim: i64,
    pub rot_dim: i64,
    pub qk_norm: bool,
    pub theta: f64,
    pub window: i64,
    pub windowed: Vec<bool>,
    pub rope: Rope,
    pub axes: [i64; 3],
    pub idx_heads: i64,
    pub idx_dim: i64,
    pub idx_budget: i64,
    pub idx_ratio: i64,
    // gated delta rule
    pub linear: Vec<bool>,
    pub nk: i64,
    pub nv: i64,
    pub dk: i64,
    pub dv: i64,
    pub conv: i64,
    pub sigmoid: bool,
    // feed-forward, experts
    pub ffn: i64,
    pub experts: i64,
    pub topk: i64,
    pub moe_ffn: i64,
    pub shared_ffn: i64,
    pub norm_topk: bool,
    pub shared_experts: i64,
    pub route_scale: f32,
    // hyper-connections, n-grams
    pub hc: i64,
    pub hc_rank: i64,
    pub ple_layers: Vec<i64>,
    pub ple_dim: i64,
    pub ple_conv: i64,
    pub ngram: i64,
    pub heads_per_ngram: i64,
    pub ngram_div: i64,
    pub seed: i64,
    pub ple_eos: i64,
    pub ngram_base: i64,
    pub gm: Gemma,
    pub ms: Muse,
    pub frames: Frames,
    /// None: not a NemoChonk
    pub chonk: Option<Chonk>,
    pub run: Loop,
}
impl Default for Config {
    fn default() -> Self {
        Config {
            form: Form::Qwen35, name: String::new(), pattern: String::new(), hidden: 0, layers: 0, vocab: 0, eps: 1e-6, ends: vec![], tied: false, next_layers: 0,
            heads: 0, kv_heads: 0, head_dim: 256, rot_dim: 64, qk_norm: false, theta: 1e7, window: 0, windowed: vec![], rope: Rope::default(), axes: [0; 3], idx_heads: 0, idx_dim: 0, idx_budget: 0, idx_ratio: 0,
            linear: vec![], nk: 16, nv: 32, dk: 128, dv: 128, conv: 4, sigmoid: false, ffn: 0, experts: 0, topk: 0, moe_ffn: 0, shared_ffn: 0, norm_topk: true, shared_experts: 0, route_scale: 1.0,
            hc: 0, hc_rank: 0, ple_layers: vec![], ple_dim: 0, ple_conv: 4, ngram: 3, heads_per_ngram: 8, ngram_div: 128, seed: 1234, ple_eos: -1, ngram_base: 0,
            gm: Gemma::default(), ms: Muse::default(), frames: Frames::default(), chonk: None, run: Loop::default(),
        }
    }
}

/// Layers with a window and without one that differ in more than that (Gemma 4).
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma {
    pub full_dim: i64,
    pub full_kv: i64,
    pub theta_local: f64,
    pub partial: f64,
    pub scale: f32,
    pub cap: f32,
    pub value_norm: bool,
    pub same_kv: bool,
    pub scalar: bool,
    pub local: Rope,
}
impl Default for Gemma {
    fn default() -> Self {
        Gemma { full_dim: 0, full_kv: 0, theta_local: 1e4, partial: 1.0, scale: 0.0, cap: 0.0, value_norm: false, same_kv: false, scalar: false, local: Rope::default() }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Muse {
    pub theta: [f64; 2],
    pub query: f32,
    pub post_eps: f32,
    pub out: f32,
}
impl Default for Muse {
    fn default() -> Self {
        Muse { theta: [5e5, 0.0], query: 1.0, post_eps: 1e-8, out: 1.0 }
    }
}

/// Audio frames among the tokens, and layers behind the last one that write their codes (Fish Audio Drama 3).
#[derive(Clone, Debug, PartialEq)]
pub struct Frames {
    pub on: bool,
    pub codes: i64,
    pub shared: i64,
    pub fed: i64,
    pub ffn: i64,
    pub eps: f32,
    pub theta: f64,
    pub first: i64,
    pub end: i64,
    pub line: i64,
}
impl Default for Frames {
    fn default() -> Self {
        Frames { on: false, codes: 0, shared: 0, fed: 1, ffn: 0, eps: 1e-6, theta: 1e7, first: 0, end: 0, line: -1 }
    }
}

pub const ATTENTION: u8 = 1;
pub const SCAN: u8 = 2;
pub const MLP: u8 = 4;
pub const EXPERTS: u8 = 8;

/// NemoChonk's parts.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Chonk {
    pub parts: Vec<u8>,
    pub latent: i64,
    pub experts_at: Vec<i64>,
    pub streams: i64,
    pub forget: f32,
    pub cap: f32,
    pub heads: i64,
    pub floor: f32,
    pub best: i64,
    pub index_eps: f32,
    pub kv8: bool,
    pub shortcut: bool,
    pub drafts: i64,
    pub next_kv8: bool,
    pub next_shortcut: bool,
}

/// Layers from `lo` to `hi` that run several times.
#[derive(Clone, Debug, PartialEq)]
pub struct Loop {
    pub lo: i64,
    pub hi: i64,
    pub times: i64,
    pub eps: f32,
}
impl Default for Loop {
    fn default() -> Self {
        Loop { lo: 0, hi: 0, times: 1, eps: 0.0 }
    }
}

/// An object that has only what differs from the value a field has by itself.
#[derive(Default)]
pub struct Says(pub Map<String, Value>);
impl Says {
    fn put<T: PartialEq + Clone + Into<Value>>(&mut self, k: &str, v: &T, none: &T) {
        if v != none {
            self.0.insert(k.into(), v.clone().into());
        }
    }
    fn real(&mut self, k: &str, v: f32, none: f32) {
        self.put(k, &f64::from(v), &f64::from(none));
    }
    /// A letter for each layer.
    fn bits(&mut self, k: &str, v: &[bool]) {
        if !v.is_empty() {
            self.0.insert(k.into(), v.iter().map(|b| if *b { '1' } else { '0' }).collect::<String>().into());
        }
    }
    fn group(&mut self, k: &str, f: impl FnOnce(&mut Says)) {
        let mut s = Says::default();
        f(&mut s);
        if !s.0.is_empty() {
            self.0.insert(k.into(), Value::Object(s.0));
        }
    }
    fn rope(&mut self, r: &Rope) {
        let d = Rope::default();
        self.put("type", &r.kind, &d.kind);
        for (k, v, none) in [("factor", r.factor, d.factor), ("context", r.context, d.context), ("low", r.low, d.low), ("high", r.high, d.high), ("beta_fast", r.beta_fast, d.beta_fast), ("beta_slow", r.beta_slow, d.beta_slow),
            ("attention", r.attention, d.attention), ("mscale", r.mscale, d.mscale), ("mscale_all", r.mscale_all, d.mscale_all)] {
            self.put(k, &v, &none);
        }
        self.put("truncate", &r.truncate, &d.truncate);
        self.put("by", &r.by, &d.by);
    }
}

impl Config {
    /// The network as the engine takes it (`korat-llm MODEL --config '{"network": 1, ..}'`).
    pub fn says(&self) -> Value {
        let (c, d) = (self, Config::default());
        let mut v = Says::default();
        v.put("name", &c.name, &d.name);
        v.put("pattern", &c.pattern, &d.pattern);
        v.put("hidden", &c.hidden, &d.hidden);
        v.put("layers", &c.layers, &d.layers);
        v.put("vocab", &c.vocab, &d.vocab);
        v.real("eps", c.eps, d.eps);
        v.put("ends", &c.ends, &d.ends);
        v.put("tied", &c.tied, &d.tied);
        v.put("next_layers", &c.next_layers, &d.next_layers);
        v.group("attention", |a| {
            for (k, v, none) in [("heads", c.heads, d.heads), ("kv_heads", c.kv_heads, d.kv_heads), ("width", c.head_dim, d.head_dim), ("turned", c.rot_dim, d.rot_dim), ("window", c.window, d.window)] {
                a.put(k, &v, &none);
            }
            a.put("norm", &c.qk_norm, &d.qk_norm);
            a.put("theta", &c.theta, &d.theta);
            a.bits("windowed", &c.windowed);
            a.group("rope", |r| r.rope(&c.rope));
            a.group("axes", |m| ["time", "row", "column"].iter().zip(&c.axes).for_each(|(k, n)| m.put(k, n, &0)));
            a.group("index", |i| [("heads", c.idx_heads), ("width", c.idx_dim), ("budget", c.idx_budget), ("ratio", c.idx_ratio)].iter().for_each(|(k, n)| i.put(k, n, &0)));
        });
        v.group("delta", |g| {
            g.bits("layers", &c.linear);
            for (k, v, none) in [("key_heads", c.nk, d.nk), ("value_heads", c.nv, d.nv), ("key", c.dk, d.dk), ("value", c.dv, d.dv), ("conv", c.conv, d.conv)] {
                g.put(k, &v, &none);
            }
            g.put("sigmoid", &c.sigmoid, &d.sigmoid);
        });
        v.put("mlp", &c.ffn, &d.ffn);
        v.group("experts", |e| {
            for (k, v) in [("n", c.experts), ("top", c.topk), ("width", c.moe_ffn), ("shared", c.shared_ffn), ("shared_experts", c.shared_experts)] {
                e.put(k, &v, &0);
            }
            e.put("sums_to_one", &c.norm_topk, &d.norm_topk);
            e.real("scale", c.route_scale, d.route_scale);
        });
        v.group("streams", |s| {
            s.put("n", &c.hc, &0);
            s.put("rank", &c.hc_rank, &0);
        });
        v.group("ngrams", |n| {
            n.put("layers", &c.ple_layers, &d.ple_layers);
            for (k, v, none) in [("width", c.ple_dim, d.ple_dim), ("conv", c.ple_conv, d.ple_conv), ("n", c.ngram, d.ngram), ("heads", c.heads_per_ngram, d.heads_per_ngram), ("divisible", c.ngram_div, d.ngram_div),
                ("seed", c.seed, d.seed), ("end", c.ple_eos, d.ple_eos), ("rows", c.ngram_base, d.ngram_base)] {
                n.put(k, &v, &none);
            }
        });
        v.group("gemma", |g| {
            let (c, d) = (&c.gm, &d.gm);
            g.put("full_width", &c.full_dim, &d.full_dim);
            g.put("full_kv", &c.full_kv, &d.full_kv);
            g.put("local_theta", &c.theta_local, &d.theta_local);
            g.put("partial", &c.partial, &d.partial);
            g.real("scale", c.scale, d.scale);
            g.real("cap", c.cap, d.cap);
            for (k, v) in [("value_norm", c.value_norm), ("same_kv", c.same_kv), ("scalar", c.scalar)] {
                g.put(k, &v, &false);
            }
            g.group("local", |r| r.rope(&c.local));
        });
        v.group("muse", |m| {
            let (c, d) = (&c.ms, &d.ms);
            m.put("windowed_theta", &c.theta[0], &d.theta[0]);
            m.put("full_theta", &c.theta[1], &d.theta[1]);
            m.real("query", c.query, d.query);
            m.real("post_eps", c.post_eps, d.post_eps);
            m.real("out", c.out, d.out);
        });
        v.group("frames", |f| {
            let (c, d) = (&c.frames, &d.frames);
            f.put("on", &c.on, &false);
            for (k, v, none) in [("codes", c.codes, d.codes), ("shared", c.shared, d.shared), ("fed", c.fed, d.fed), ("mlp", c.ffn, d.ffn), ("first", c.first, d.first), ("end", c.end, d.end), ("line", c.line, d.line)] {
                f.put(k, &v, &none);
            }
            f.real("eps", c.eps, d.eps);
            f.put("theta", &c.theta, &d.theta);
        });
        if let Some(k) = &c.chonk {
            // (experts and pages as those of the families with such parts)
            v.group("wide", |w| {
                w.0.insert("on".into(), json!(true));
                w.put("full_heads", &c.heads, &0);
                w.put("set", &k.parts.iter().map(|_| 1u64).collect::<Vec<_>>(), &vec![]);
            });
            v.group("parts", |s| {
                s.0.insert("on".into(), json!(true));
                s.put("of", &k.parts.iter().map(|p| u64::from(*p)).collect::<Vec<_>>(), &vec![]);
                s.real("norm_eps", c.eps, 1e-5);
                s.0.insert("relu2".into(), json!(true));
                s.put("latent", &k.latent, &0);
                s.put("experts_at", &k.experts_at, &vec![]);
            });
            v.group("nemochonk", |n| {
                n.0.insert("on".into(), json!(true));
                n.put("streams", &k.streams, &3);
                n.real("forget", k.forget, 0.1);
                n.real("cap", k.cap, 16.0);
                n.put("heads", &k.heads, &24);
                n.real("floor", k.floor, 0.0);
                n.put("best", &k.best, &2048);
                n.real("index_eps", k.index_eps, 1e-6);
                n.put("kv8", &k.kv8, &true);
                n.put("shortcut", &k.shortcut, &true);
                n.put("drafts", &k.drafts, &0);
                n.put("next_kv8", &k.next_kv8, &false);
                n.put("next_shortcut", &k.next_shortcut, &true);
            });
        }
        v.group("loop", |l| {
            l.put("from", &c.run.lo, &0);
            l.put("to", &c.run.hi, &0);
            l.put("times", &c.run.times, &1);
            l.real("eps", c.run.eps, 0.0);
        });
        v.0.insert("network".into(), json!(1));
        v.0.insert("form".into(), json!(c.form.name()));
        Value::Object(v.0)
    }
}
