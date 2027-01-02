//! networks LIST: the network of each config.json, params.json or GGUF file named in LIST and how it sees, a line of JSON each, as `korat-llm network FILE..` writes them.

use language::disk::{Disk, Drive, parent};
use language::{model, sight};

fn main() {
    let list = std::fs::read_to_string(std::env::args().nth(1).expect("a list of files")).unwrap();
    let from = Drive("/".into());
    for f in list.lines() {
        let d = Disk::new(&from);
        let path = f.trim_start_matches('/');
        let mut j = match language::network_of(&d, path) {
            Ok(c) => serde_json::json!({"file": f, "network": c.says()}),
            Err(e) => serde_json::json!({"file": f, "error": e}),
        };
        let m = model::at(&d, if path.ends_with(".json") { parent(path) } else { path });
        if j["error"].is_null() && m.is_ours() {
            match sight::by_configuration(&m, m.eyes().as_deref()) {
                Ok(s) => j["sight"] = s.into(),
                Err(e) => j["sight"] = e.into(),
            }
        }
        println!("{j}");
    }
}
