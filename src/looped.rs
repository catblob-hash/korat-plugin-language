//! Language models some of whose layers run several times a token on the same weights: which, how often, and what makes the stream anew where a round begins (engine/src/llm/loop.cpp).
//! ACE-Music V1 Flash's planner: Qwen3.5-2B whose layers 8 to 15 run once, twice or three times.

use serde_json::Value;

use crate::config::{Out, need, or};
use crate::disk::{Disk, join};
use crate::network::{Config, Form};

/// `folder`: where the model lies; `has`: a tensor of its.
pub fn of(d: &Disk, folder: &str, has: &dyn Fn(&str) -> bool, c: &mut Config) -> Out<()> {
    if c.form != Form::Qwen35 {
        return Ok(());
    }
    if let Some(j) = d.json(&join(folder, "loop/config.json")) {
        said(&j, c)?;
    } else if has("projection.weight") && (has("initial_state.weight") || has("scale")) || has("loop.projection.weight") {
        (c.run.lo, c.run.hi, c.run.times, c.run.eps) = (c.layers / 3, 2 * c.layers / 3, 2, 1e-6);
    } else {
        return Ok(());
    }
    let r = &c.run;
    if r.lo < 1 || r.hi <= r.lo || r.hi > c.layers || !(1..=8).contains(&r.times) || c.hc != 0 || c.experts > 0 {
        return Err(format!("layers {} to {}, {} times", r.lo, r.hi, r.times));
    }
    Ok(())
}

fn said(j: &Value, c: &mut Config) -> Out<()> {
    let at: Vec<i64> = or(j, "layout", vec![8, 8, 8])?;
    if at.len() != 3 || at.iter().sum::<i64>() != c.layers {
        return Err(format!("loop/config.json: not a layout of {} layers", c.layers));
    }
    (c.run.lo, c.run.hi, c.run.times) = (at[0], at[0] + at[1], or(j, "depth", 2)?);
    if or(j, "injection", String::new())? == "orthoinj" {
        c.run.eps = need(j, "ortho_eps")?;
    }
    Ok(())
}
