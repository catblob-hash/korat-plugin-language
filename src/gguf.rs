//! The header of a GGUF file: its metadata and what tensors it has, never their data.

use std::collections::HashMap;
use std::io::{BufReader, Read, Seek};

use serde_json::{Map, Value, json};

#[derive(Debug, Clone, Default)]
pub struct Gguf {
    pub version: u32,
    /// metadata: scalars, strings and arrays of up to 1024 elements (longer ones, like the tokenizer's, only when asked for)
    pub kv: Map<String, Value>,
    /// every array's (element type, length), kept or not
    pub arrays: HashMap<String, (u32, u64)>,
    /// where an array of bytes begins (files kept in the file: audio.cpp's)
    pub bytes_at: HashMap<String, u64>,
    pub tensors: Vec<GgufTensor>,
    /// where the tensor data starts (tensor offsets are relative to it)
    pub data_at: u64,
}

#[derive(Debug, Clone)]
pub struct GgufTensor {
    pub name: String,
    /// ggml order: dims[0] is the innermost one (the row length)
    pub dims: Vec<u64>,
    /// ggml type id (see [`ggml_type`])
    pub ty: u32,
    pub offset: u64,
}

/// ggml tensor types by id: (name, elements per block, bytes per block), as ggml.h / gguf-py's GGML_QUANT_SIZES.
pub fn ggml_type(id: u32) -> Option<(&'static str, u64, u64)> {
    Some(match id {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        15 => ("Q8_K", 256, 292),
        16 => ("IQ2_XXS", 256, 66),
        17 => ("IQ2_XS", 256, 74),
        18 => ("IQ3_XXS", 256, 98),
        19 => ("IQ1_S", 256, 50),
        20 => ("IQ4_NL", 32, 18),
        21 => ("IQ3_S", 256, 110),
        22 => ("IQ2_S", 256, 82),
        23 => ("IQ4_XS", 256, 136),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        29 => ("IQ1_M", 256, 56),
        30 => ("BF16", 1, 2),
        34 => ("TQ1_0", 256, 54),
        35 => ("TQ2_0", 256, 66),
        39 => ("MXFP4", 32, 17),
        40 => ("NVFP4", 64, 36),
        41 => ("Q1_0", 128, 18),
        42 => ("Q2_0", 64, 18),
        // (Prism ML's: 2-bit codes and five ternary weights a byte, a scale per 128)
        142 => ("PQ2_0", 128, 34),
        143 => ("PTQ1_0", 128, 28),
        _ => return None,
    })
}

/// llama.cpp's file types (llama_ftype: general.file_type) by name.
fn file_type_name(ft: u64) -> Option<&'static str> {
    Some(match ft {
        0 => "F32", 1 => "F16", 2 => "Q4_0", 3 => "Q4_1", 7 => "Q8_0", 8 => "Q5_0", 9 => "Q5_1", 10 => "Q2_K",
        11 => "Q3_K_S", 12 => "Q3_K_M", 13 => "Q3_K_L", 14 => "Q4_K_S", 15 => "Q4_K_M", 16 => "Q5_K_S", 17 => "Q5_K_M",
        18 => "Q6_K", 19 => "IQ2_XXS", 20 => "IQ2_XS", 21 => "Q2_K_S", 22 => "IQ3_XS", 23 => "IQ3_XXS", 24 => "IQ1_S",
        25 => "IQ4_NL", 26 => "IQ3_S", 27 => "IQ3_M", 28 => "IQ2_S", 29 => "IQ2_M", 30 => "IQ4_XS", 31 => "IQ1_M",
        32 => "BF16", 36 => "TQ1_0", 37 => "TQ2_0", 38 => "MXFP4_MOE", 39 => "NVFP4", 40 => "Q1_0", 41 => "Q2_0",
        _ => return None,
    })
}

impl GgufTensor {
    pub fn numel(&self) -> u64 {
        self.dims.iter().fold(1, |n, d| n.saturating_mul(*d))
    }
    /// Row-major shape (safetensors / PyTorch order): the ggml dims reversed.
    pub fn shape(&self) -> Vec<u64> {
        self.dims.iter().rev().copied().collect()
    }
    /// Stored bytes (0 for a type this reader does not know).
    pub fn bytes(&self) -> u64 {
        ggml_type(self.ty).map_or(0, |(_, blk, size)| (self.numel() / blk).saturating_mul(size))
    }
}

impl Gguf {
    pub fn str(&self, k: &str) -> &str {
        self.kv.get(k).and_then(|v| v.as_str()).unwrap_or("")
    }
    pub fn uint(&self, k: &str) -> Option<u64> {
        self.kv.get(k).and_then(|v| v.as_u64().or_else(|| v.as_i64().map(|i| i.max(0) as u64)))
    }
    pub fn tensor(&self, name: &str) -> Option<&GgufTensor> {
        self.tensors.iter().find(|t| t.name == name)
    }
    /// End of the tensor data: the file is at least this long when complete.
    pub fn data_end(&self) -> u64 {
        // (no tensors, the first part of some split files: nothing behind the header, not even its padding)
        self.tensors.iter().map(|t| self.data_at.saturating_add(t.offset).saturating_add(t.bytes())).max().unwrap_or(0)
    }
    /// A llama.cpp language model (token_embd, blk.N.*), not an mmproj or a ComfyUI-GGUF diffusion model. (The first part of a split file may have the
    /// metadata alone: a tokenizer among them.)
    pub fn is_llm(&self) -> bool {
        let named = self.tensors.iter().any(|t| t.name == "token_embd.weight" || t.name.starts_with("blk."));
        let head = self.tensors.is_empty() && self.uint("split.count").is_some_and(|n| n > 1) && !self.str("tokenizer.ggml.model").is_empty();
        self.str("general.type") != "mmproj" && (named || head) && !self.is_layer() && !self.is_drafter()
    }
    /// The next-token layer of a model in a file of its own (`mtp-*.gguf`: the tables, and one block behind those of the model): no model by itself.
    pub fn is_layer(&self) -> bool {
        self.has_layer() && !self.tensors.iter().any(|t| t.name.starts_with("blk.0."))
    }
    /// A block drafter (`dflash-*.gguf`: DFlash 2 and its relatives): guesses for a language model beside it, no model by itself.
    pub fn is_drafter(&self) -> bool {
        self.str("general.architecture") == "dflash"
    }
    /// ... of the kind korat-llm runs (DFlash 2, whose blocks are chosen among candidates), for a model this wide.
    pub fn drafts_for(&self, hidden: Option<u64>) -> bool {
        self.is_drafter() && self.uint("dflash.selector_rank").is_some_and(|r| r > 0) && hidden.is_some() && self.uint("dflash.embedding_length") == hidden
    }
    /// It has a next-token layer (`nextn`).
    pub fn has_layer(&self) -> bool {
        self.tensors.iter().any(|t| t.name.contains(".nextn.eh_proj"))
    }
    /// LLM hidden size: <arch>.embedding_length, else the width of the token embedding ([vocab, hidden] row-major).
    pub fn hidden(&self) -> Option<u64> {
        let arch = self.str("general.architecture");
        self.uint(&format!("{arch}.embedding_length")).or_else(|| self.tensor("token_embd.weight").and_then(|t| t.shape().get(1).copied()))
    }
}

struct Rd<R: Read + Seek>(BufReader<R>);
impl<R: Read + Seek> Rd<R> {
    fn bytes<const N: usize>(&mut self) -> Option<[u8; N]> {
        let mut b = [0u8; N];
        self.0.read_exact(&mut b).ok()?;
        Some(b)
    }
    fn u32(&mut self) -> Option<u32> {
        self.bytes().map(u32::from_le_bytes)
    }
    fn u64(&mut self) -> Option<u64> {
        self.bytes().map(u64::from_le_bytes)
    }
    fn skip(&mut self, n: u64) -> Option<()> {
        self.0.seek_relative(i64::try_from(n).ok()?).ok()
    }
    fn string(&mut self) -> Option<String> {
        let n = self.u64()?;
        if n > 64 << 20 {
            return None;
        }
        // (as it comes, not as much as it says: a file cut short has no 64 MB to give)
        let mut b = Vec::new();
        (&mut self.0).take(n).read_to_end(&mut b).ok()?;
        if b.len() as u64 != n {
            return None;
        }
        Some(String::from_utf8(b).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }
    fn scalar(&mut self, t: u32) -> Option<Value> {
        Some(match t {
            0 => json!(self.bytes::<1>()?[0]),
            1 => json!(self.bytes::<1>()?[0] as i8),
            2 => json!(u16::from_le_bytes(self.bytes()?)),
            3 => json!(i16::from_le_bytes(self.bytes()?)),
            4 => json!(self.u32()?),
            5 => json!(i32::from_le_bytes(self.bytes()?)),
            6 => Value::from(f32::from_le_bytes(self.bytes()?) as f64),
            7 => json!(self.bytes::<1>()?[0] != 0),
            8 => json!(self.string()?),
            10 => json!(self.u64()?),
            11 => json!(i64::from_le_bytes(self.bytes()?)),
            12 => Value::from(f64::from_le_bytes(self.bytes()?)),
            _ => return None,
        })
    }
    fn array(&mut self, et: u32, n: u64) -> Option<Value> {
        // (lists of lists: no file has them, and a crafted one goes as deep as the stack does not)
        if n > 1 << 24 || et == 9 {
            return None;
        }
        (0..n).map(|_| self.scalar(et)).collect::<Option<Vec<_>>>().map(Value::Array)
    }
    fn skip_array(&mut self, et: u32, n: u64) -> Option<()> {
        let size = match et {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => return (0..n).try_for_each(|_| self.u64().and_then(|len| self.skip(len))),
            _ => return None,
        };
        self.skip(n.checked_mul(size)?)
    }
}

/// The header of a GGUF file (v2 / v3, little endian) of `len` bytes. Arrays longer than 1024 elements are skipped (their type and length
/// kept in `arrays`) unless named in `want`: an LLM's header holds its whole tokenizer (megabytes of strings).
pub fn read_gguf(file: impl Read + Seek, len: u64, want: &[&str]) -> Option<Gguf> {
    let mut rd = Rd(BufReader::with_capacity(1 << 18, file));
    if &rd.bytes::<4>()? != b"GGUF" {
        return None;
    }
    let mut g = Gguf { version: rd.u32()?, ..Gguf::default() };
    // (v1 had 32-bit counts; a big-endian file reads as a huge version)
    if !(2..=3).contains(&g.version) {
        return None;
    }
    let (n_tensors, n_kv) = (rd.u64()?, rd.u64()?);
    if n_tensors > 1 << 22 || n_kv > 1 << 20 {
        return None;
    }
    for _ in 0..n_kv {
        let key = rd.string()?;
        let t = rd.u32()?;
        let v = if t == 9 {
            let (et, n) = (rd.u32()?, rd.u64()?);
            g.arrays.insert(key.clone(), (et, n));
            if et == 0 {
                g.bytes_at.insert(key.clone(), rd.0.stream_position().ok()?);
            }
            if n > 1024 && !want.contains(&key.as_str()) && !(et != 0 && key.starts_with("audiocpp.embedded_files.")) {
                rd.skip_array(et, n)?;
                continue;
            }
            rd.array(et, n)?
        } else {
            rd.scalar(t)?
        };
        g.kv.insert(key, v);
    }
    for _ in 0..n_tensors {
        let name = rd.string()?;
        let nd = rd.u32()?;
        if nd > 8 {
            return None;
        }
        let dims = (0..nd).map(|_| rd.u64()).collect::<Option<Vec<_>>>()?;
        let (ty, offset) = (rd.u32()?, rd.u64()?);
        g.tensors.push(GgufTensor { name, dims, ty, offset });
    }
    let end = rd.0.stream_position().ok()?;
    let align = g.uint("general.alignment").filter(|a| (1..=1 << 20).contains(a)).unwrap_or(32);
    g.data_at = end.div_ceil(align) * align;
    old_q2(&mut g, align, len);
    Some(g)
}

/// Ternary files of before Q2_0 was settled have a scale per 128 weights, not 64, under the same number: seen by how far apart the tensors
/// lie (engine/src/core/gguf.cpp `parse`).
fn old_q2(g: &mut Gguf, align: u64, len: u64) {
    if !g.tensors.iter().any(|t| t.ty == 42) {
        return;
    }
    let mut at: Vec<u64> = g.tensors.iter().map(|t| t.offset).collect();
    at.sort_unstable();
    let room = |o: u64| at.get(at.partition_point(|a| *a <= o)).copied().unwrap_or(len.saturating_sub(g.data_at)).saturating_sub(o);
    let (mut old, mut now) = (false, false);
    for t in g.tensors.iter().filter(|t| t.ty == 42 && t.dims.first().is_some_and(|d| d % 128 == 0)) {
        let (n64, n128, have) = (t.bytes(), t.numel() / 128 * 34, room(t.offset));
        now |= have >= n64;
        old |= have < n64 && have >= n128 && have <= n128.div_ceil(align) * align;
    }
    if old && !now {
        g.tensors.iter_mut().filter(|t| t.ty == 42).for_each(|t| t.ty = 142);
    }
}

/// Weight format of a GGUF file: "gguf " and its llama.cpp file type (else the quantised type holding the most bytes,
/// else the plain one, named bf16 / fp16 / fp32 as for safetensors), and " mix" when its tensors use several quantised
/// types (llama.cpp's per-tensor low-bit mixes).
pub fn gguf_format(g: &Gguf) -> String {
    let mut by: HashMap<u32, u64> = HashMap::new();
    for t in &g.tensors {
        *by.entry(t.ty).or_default() += t.bytes();
    }
    let quant: Vec<(u32, u64)> = by.iter().filter(|(t, _)| ggml_type(**t).is_some_and(|x| x.1 > 1)).map(|(t, b)| (*t, *b)).collect();
    let top = |v: &[(u32, u64)]| v.iter().max_by_key(|(t, b)| (*b, std::cmp::Reverse(*t))).and_then(|(t, _)| ggml_type(*t)).map(|x| x.0);
    let all: Vec<(u32, u64)> = by.into_iter().collect();
    let main = g.uint("general.file_type").and_then(file_type_name).or_else(|| top(&quant)).or_else(|| top(&all)).unwrap_or("");
    let main = match main {
        "BF16" => "bf16",
        "F16" => "fp16",
        "F32" => "fp32",
        m => m,
    };
    format!("gguf {main}{}", if quant.len() > 1 { " mix" } else { "" }).trim_end().to_string()
}

/// `general.architecture` alone, which stands among the first of the metadata (None: not in front of the first list).
pub fn architecture(file: impl Read + Seek) -> Option<String> {
    let mut rd = Rd(BufReader::with_capacity(4096, file));
    if &rd.bytes::<4>()? != b"GGUF" || !(2..=3).contains(&rd.u32()?) {
        return None;
    }
    let (_, n) = (rd.u64()?, rd.u64()?);
    for _ in 0..n.min(256) {
        let key = rd.string()?;
        match rd.u32()? {
            8 if key == "general.architecture" => return rd.string(),
            9 => {
                let (et, n) = (rd.u32()?, rd.u64()?);
                rd.skip_array(et, n)?;
            }
            t => drop(rd.scalar(t)?),
        }
    }
    None
}

/// A long list as it lies in the file: numbers of a kind, or texts one behind the other.
pub struct List {
    pub kind: u32,
    pub bytes: Vec<u8>,
    /// where each text ends
    pub ends: Vec<u32>,
}

impl List {
    pub fn texts(&self) -> impl Iterator<Item = std::borrow::Cow<'_, str>> {
        self.ends.iter().scan(0, |from, end| Some(String::from_utf8_lossy(&self.bytes[std::mem::replace(from, *end as usize)..*end as usize])))
    }
    /// Whole numbers (1 for any that is none).
    pub fn numbers(&self) -> Vec<i64> {
        match self.kind {
            4 | 5 => self.bytes.chunks_exact(4).map(|b| i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))).collect(),
            10 | 11 => self.bytes.chunks_exact(8).map(|b| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])).collect(),
            0 | 1 => self.bytes.iter().map(|b| i64::from(*b)).collect(),
            _ => Vec::new(),
        }
    }
}

/// These lists.
pub fn lists_of(file: impl Read + Seek, want: &[&str]) -> Option<HashMap<String, List>> {
    const MOST: u64 = 1 << 24;
    let mut out = HashMap::new();
    let mut rd = Rd(BufReader::with_capacity(1 << 20, file));
    rd.bytes::<8>()?;
    let (_, n) = (rd.u64()?, rd.u64()?);
    for _ in 0..n.min(1 << 20) {
        let key = rd.string()?;
        let t = rd.u32()?;
        if t != 9 {
            rd.scalar(t)?;
            continue;
        }
        let (kind, n) = (rd.u32()?, rd.u64()?);
        if !want.contains(&key.as_str()) || n > MOST {
            rd.skip_array(kind, n)?;
            continue;
        }
        let mut l = List { kind, bytes: Vec::new(), ends: Vec::new() };
        if kind == 8 {
            l.ends.reserve(n as usize);
            for _ in 0..n {
                let len = rd.u64().filter(|n| *n <= 1 << 20)?;
                if (&mut rd.0).take(len).read_to_end(&mut l.bytes).ok()? as u64 != len {
                    return None;
                }
                l.ends.push(u32::try_from(l.bytes.len()).ok()?);
            }
        } else {
            let len = n * match kind { 0 | 1 | 7 => 1, 2 | 3 => 2, 4..=6 => 4, 10..=12 => 8, _ => return None };
            if (&mut rd.0).take(len).read_to_end(&mut l.bytes).ok()? as u64 != len {
                return None;
            }
        }
        out.insert(key, l);
        if out.len() == want.len() {
            break;
        }
    }
    Some(out)
}

/// Some of the texts of a long list, by their places.
pub fn texts_of(file: impl Read + Seek, list: &str, at: &[u64]) -> HashMap<u64, String> {
    let mut out = HashMap::new();
    let read = || -> Option<()> {
        let mut rd = Rd(BufReader::with_capacity(1 << 18, file));
        rd.bytes::<8>()?;
        let (_, n) = (rd.u64()?, rd.u64()?);
        for _ in 0..n.min(1 << 20) {
            let key = rd.string()?;
            let t = rd.u32()?;
            if t != 9 {
                rd.scalar(t)?;
                continue;
            }
            let (et, n) = (rd.u32()?, rd.u64()?);
            if key != list || et != 8 {
                rd.skip_array(et, n)?;
                continue;
            }
            let last = at.iter().copied().max()?;
            for i in 0..n.min(last + 1) {
                if at.contains(&i) {
                    out.insert(i, rd.string()?);
                } else {
                    let len = rd.u64()?;
                    rd.skip(len)?;
                }
            }
            return Some(());
        }
        None
    };
    let _ = read();
    out
}
