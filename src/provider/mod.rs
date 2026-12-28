//! The model abstraction. A provider takes neutral messages + tool specs and
//! returns one neutral assistant message. Adding a backend = one new file.

pub mod anthropic;
pub mod ollama;
pub mod openai;

use std::time::Duration;

use anyhow::{anyhow, Result};
use serde_json::Value;

use crate::message::Message;

#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema for the tool's input object.
    pub schema: Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    EndTurn,
    ToolUse,
    MaxTokens,
    Refusal,
    Other(String),
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

pub struct Request<'a> {
    pub system: &'a str,
    pub messages: &'a [Message],
    pub tools: &'a [ToolSpec],
    pub max_tokens: u32,
}

pub struct Response {
    pub message: Message,
    pub stop: StopReason,
    pub usage: Usage,
}

pub trait Provider {
    fn name(&self) -> &str;
    fn model(&self) -> &str;
    fn complete(&self, req: &Request) -> Result<Response>;
}

pub(crate) fn http_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(Duration::from_secs(600))
        .build()
}

/// POST a JSON body and return the JSON response, turning HTTP errors into
/// readable messages that include the provider's error body.
pub(crate) fn post_json(
    http: &ureq::Agent,
    url: &str,
    headers: &[(&str, String)],
    body: &Value,
) -> Result<Value> {
    let mut req = http.post(url);
    for (k, v) in headers {
        req = req.set(k, v);
    }
    match req.send_json(body) {
        Ok(resp) => Ok(resp.into_json()?),
        Err(ureq::Error::Status(code, resp)) => {
            let text = resp.into_string().unwrap_or_default();
            Err(anyhow!("HTTP {code} from {url}: {text}"))
        }
        // Don't format the transport error itself: for header problems ureq
        // includes the header value, which may be an API key.
        Err(ureq::Error::Transport(t)) => Err(anyhow!(
            "request to {url} failed ({:?}){}",
            t.kind(),
            t.message().filter(|m| !m.contains("header")).map(|m| format!(": {m}")).unwrap_or_default()
        )),
    }
}
