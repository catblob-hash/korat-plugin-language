//! Language models: what a model folder, a file of weights or a GGUF file is, written down once for the engine and the back end (docs/kernels.md, "Models that are described, not driven").

pub mod bare;
pub mod chonk;
pub mod config;
pub mod describe;
pub mod disk;
pub mod folder;
pub mod from_gguf;
pub mod gguf;
pub mod looped;
pub mod model;
pub mod network;
pub mod sight;
pub mod tensors;
pub mod vocab;
pub mod words;

use config::Out;
use disk::Disk;
use korat_plugin::{Call, Error, Json, Result, plugin};
use network::Config;

plugin!("../plugin.json", { "describe" => described });

/// `path`, `whole` -> `description`, `tokenizer`.
fn described(call: &mut Call) -> Result {
    let (path, whole) = (call.text("path")?, call.on("whole"));
    let (d, t) = describe::describe(&Disk::new(call), &path, whole).map_err(Error::new)?;
    call.give("description", plain(&d));
    if let Some(t) = t {
        call.give("tokenizer", t);
    }
    Ok(())
}

/// JSON in ASCII alone: a text that leaves a plugin loses the signs nobody sees, and some tokens are such signs.
pub fn plain(v: &Json) -> String {
    let t = v.to_string();
    if t.bytes().all(|b| (0x20..0x7f).contains(&b)) {
        return t;
    }
    let mut out = String::with_capacity(t.len() + t.len() / 2);
    t.chars().for_each(|c| if (' '..='~').contains(&c) { out.push(c) } else { escaped(c, &mut out) });
    out
}

/// A text as it stands between the quotes of such JSON.
pub fn ascii(t: &str, out: &mut String) {
    if t.bytes().all(|b| (0x20..0x7f).contains(&b) && b != b'"' && b != b'\\') {
        return out.push_str(t);
    }
    for c in t.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            ' '..='~' => out.push(c),
            _ => escaped(c, out),
        }
    }
}

fn escaped(c: char, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for u in c.encode_utf16(&mut [0; 2]) {
        out.push_str("\\u");
        [12, 8, 4, 0].iter().for_each(|s| out.push(char::from(HEX[usize::from(*u >> s & 15)])));
    }
}

/// The network of a file: a config.json, Mistral's params.json, a GGUF model.
pub fn network_of(d: &Disk, path: &str) -> Out<Config> {
    if folder::is_gguf(path) {
        return gguf_network(d, path);
    }
    let mut c = config::load(&d.json(path).ok_or("not a readable JSON file")?)?;
    looped::of(d, disk::parent(path), &|_| false, &mut c)?;
    Ok(c)
}

/// ... of a GGUF file (of a split one its first part).
pub fn gguf_network(d: &Disk, path: &str) -> Out<Config> {
    let g = d.gguf(path).ok_or("not a readable GGUF file")?;
    let more: Vec<gguf::Gguf> = folder::parts(path).iter().skip(1).map(|p| d.gguf(p).map(|g| (*g).clone()).ok_or_else(|| format!("{} is missing", disk::name_of(p)))).collect::<Out<_>>()?;
    let inside = from_gguf::inside(d, path, &g, "config.json").and_then(|b| String::from_utf8(b).ok());
    let mut c = config::load(&from_gguf::config(&from_gguf::Meta::new(&g, more, inside))?)?;
    from_gguf::turned(d, path, &g, &mut c)?;
    // (HOT-Step's file names them so, and counts its layers by visits)
    let by_visits = g.kv.contains_key(&format!("{}.loop.depth", g.str("general.architecture")));
    let has = |n: &str| g.tensor(n).is_some() || by_visits && matches!(n, "projection.weight" | "scale") && g.tensor(&format!("loop.{}", n.trim_end_matches(".weight"))).is_some();
    looped::of(d, disk::parent(path), &has, &mut c)?;
    Ok(c)
}

#[cfg(test)]
mod tests;
