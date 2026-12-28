//! Finding a local Ollama server and its installed models. Chat itself goes
//! through Ollama's OpenAI-compatible endpoint (see `openai.rs`).

use std::time::Duration;

use anyhow::{anyhow, Result};
use serde_json::Value;

/// Server root without a trailing slash, from an explicit URL (with or without
/// `/v1`) or an OLLAMA_HOST value, which may lack a scheme and port.
pub fn root(host: Option<&str>) -> String {
    let host = host.map(str::trim).filter(|h| !h.is_empty()).unwrap_or("localhost");
    let host = host.trim_end_matches('/').trim_end_matches("/v1").trim_end_matches('/');
    if host.contains("://") {
        return host.to_string();
    }
    // 0.0.0.0 is an address to listen on, not one to connect to.
    let host = host.replace("0.0.0.0", "localhost");
    if host.contains(':') {
        format!("http://{host}")
    } else {
        format!("http://{host}:11434")
    }
}

/// Installed models that can chat.
pub fn list_models(root: &str) -> Result<Vec<String>> {
    let http = ureq::AgentBuilder::new().timeout(Duration::from_secs(10)).build();
    let resp: Value = http
        .get(&format!("{root}/api/tags"))
        .call()
        .map_err(|e| anyhow!("can't list Ollama models (is Ollama running at {root}?): {e}"))?
        .into_json()?;
    Ok(chat_models(&resp))
}

fn chat_models(tags: &Value) -> Vec<String> {
    tags["models"]
        .as_array()
        .into_iter()
        .flatten()
        // Embedding models can't chat. Older servers don't report capabilities.
        .filter(|m| m["capabilities"].as_array().map_or(true, |c| c.iter().any(|c| c == "completion")))
        .filter_map(|m| m["name"].as_str().map(String::from))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn root_accepts_urls_and_ollama_host_forms() {
        for (host, want) in [
            (None, "http://localhost:11434"),
            (Some("http://localhost:11434/v1/"), "http://localhost:11434"),
            (Some("0.0.0.0"), "http://localhost:11434"),
            (Some("box:9000"), "http://box:9000"),
            (Some("https://ollama.example"), "https://ollama.example"),
        ] {
            assert_eq!(root(host), want);
        }
    }

    #[test]
    fn embedding_models_are_not_offered() {
        let tags = json!({"models": [
            {"name": "chat", "capabilities": ["completion", "tools"]},
            {"name": "embed", "capabilities": ["embedding"]},
            {"name": "old-server"},
        ]});
        assert_eq!(chat_models(&tags), ["chat", "old-server"]);
    }
}
