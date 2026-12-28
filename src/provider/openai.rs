//! OpenAI-compatible Chat Completions adapter. Covers OpenAI itself plus the
//! many servers that speak the same protocol: Ollama, OpenRouter, vLLM,
//! LM Studio, llama.cpp server, Together, Groq, etc. (point --base-url at them).

use anyhow::{anyhow, Result};
use serde_json::{json, Value};

use super::{http_agent, post_json, Provider, Request, Response, StopReason, Usage};
use crate::message::{Block, Message, Role};

pub struct OpenAiCompat {
    name: &'static str,
    http: ureq::Agent,
    api_key: Option<String>,
    model: String,
    base_url: String,
    /// Sent as `reasoning_effort` (OpenAI, Ollama thinking models) when set.
    effort: Option<String>,
}

impl OpenAiCompat {
    pub fn new(
        name: &'static str,
        model: String,
        base_url: Option<String>,
        api_key: Option<String>,
        effort: Option<String>,
    ) -> Self {
        Self {
            name,
            http: http_agent(),
            api_key,
            model,
            base_url: base_url
                .unwrap_or_else(|| "https://api.openai.com/v1".into())
                .trim_end_matches('/')
                .to_string(),
            effort,
        }
    }

    fn encode_messages(system: &str, messages: &[Message]) -> Vec<Value> {
        let mut out = vec![json!({ "role": "system", "content": system })];
        for m in messages {
            match m.role {
                Role::User => {
                    // Tool results become separate `tool` messages; they must
                    // directly follow the assistant message that called them.
                    let mut text = Vec::new();
                    for b in &m.content {
                        match b {
                            Block::ToolResult { id, content, is_error } => {
                                let content = if *is_error {
                                    format!("ERROR: {content}")
                                } else {
                                    content.clone()
                                };
                                out.push(json!({
                                    "role": "tool",
                                    "tool_call_id": id,
                                    "content": content,
                                }));
                            }
                            Block::Text { text: t } => text.push(t.as_str()),
                            _ => {}
                        }
                    }
                    if !text.is_empty() {
                        out.push(json!({ "role": "user", "content": text.join("\n") }));
                    }
                }
                Role::Assistant => {
                    let text = m.text();
                    let calls: Vec<Value> = m
                        .tool_calls()
                        .into_iter()
                        .map(|(id, name, input)| {
                            json!({
                                "id": id,
                                "type": "function",
                                "function": { "name": name, "arguments": input.to_string() },
                            })
                        })
                        .collect();
                    let mut msg = json!({
                        "role": "assistant",
                        "content": if text.is_empty() { Value::Null } else { Value::String(text) },
                    });
                    if !calls.is_empty() {
                        msg["tool_calls"] = Value::Array(calls);
                    }
                    out.push(msg);
                }
            }
        }
        out
    }
}

impl Provider for OpenAiCompat {
    fn name(&self) -> &str {
        self.name
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn complete(&self, req: &Request) -> Result<Response> {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.schema,
                    }
                })
            })
            .collect();

        // max_tokens is deliberately not sent: OpenAI reasoning models reject it
        // (they want max_completion_tokens) and other servers vary.
        let mut body = json!({
            "model": self.model,
            "messages": Self::encode_messages(req.system, req.messages),
        });
        if !tools.is_empty() {
            body["tools"] = Value::Array(tools);
        }
        if let Some(e) = &self.effort {
            body["reasoning_effort"] = Value::String(e.clone());
        }

        let mut headers = vec![];
        if let Some(key) = &self.api_key {
            headers.push(("Authorization", format!("Bearer {key}")));
        }

        let url = format!("{}/chat/completions", self.base_url);
        let resp = post_json(&self.http, &url, &headers, &body)?;

        let choice = resp["choices"]
            .get(0)
            .ok_or_else(|| anyhow!("no choices in response: {resp}"))?;
        let msg = &choice["message"];

        let mut content = Vec::new();
        if let Some(text) = msg["content"].as_str() {
            if !text.is_empty() {
                content.push(Block::Text { text: text.to_string() });
            }
        }
        if let Some(calls) = msg["tool_calls"].as_array() {
            for (i, c) in calls.iter().enumerate() {
                let args = c["function"]["arguments"].clone();
                // Arguments arrive as a JSON string; some servers send an object.
                let input = match &args {
                    Value::String(s) => {
                        serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone()))
                    }
                    other => other.clone(),
                };
                content.push(Block::ToolCall {
                    id: c["id"]
                        .as_str()
                        .map(String::from)
                        .unwrap_or_else(|| format!("call_{i}")),
                    name: c["function"]["name"].as_str().unwrap_or_default().to_string(),
                    input,
                });
            }
        }

        // Small local models (e.g. qwen2.5-coder via Ollama) often write the
        // call as JSON in the text instead of using tool_calls. Recover those,
        // but only for names of tools we actually offered.
        let mut recovered = false;
        if !content.iter().any(|b| matches!(b, Block::ToolCall { .. })) {
            let offered: Vec<&str> = req.tools.iter().map(|t| t.name.as_str()).collect();
            if let Some(Block::Text { text }) = content.first() {
                let (rest, calls) = extract_text_tool_calls(text, &offered);
                if !calls.is_empty() {
                    recovered = true;
                    content.clear();
                    if !rest.trim().is_empty() {
                        content.push(Block::Text { text: rest.trim().to_string() });
                    }
                    for (i, (name, input)) in calls.into_iter().enumerate() {
                        content.push(Block::ToolCall { id: format!("text_call_{i}"), name, input });
                    }
                }
            }
        }

        let stop = match choice["finish_reason"].as_str().unwrap_or("") {
            _ if recovered => StopReason::ToolUse,
            "stop" => StopReason::EndTurn,
            "tool_calls" | "function_call" => StopReason::ToolUse,
            "length" => StopReason::MaxTokens,
            "content_filter" => StopReason::Refusal,
            other => StopReason::Other(other.to_string()),
        };

        let usage = Usage {
            input_tokens: resp["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
            output_tokens: resp["usage"]["completion_tokens"].as_u64().unwrap_or(0),
        };

        Ok(Response {
            message: Message { role: Role::Assistant, content },
            stop,
            usage,
        })
    }
}

/// Find tool calls written as JSON objects in plain text: `{"name": ...,
/// "arguments": {...}}`, bare, in a code fence or in <tool_call> tags. Returns
/// the text with those objects removed, and the calls.
fn extract_text_tool_calls(text: &str, offered: &[&str]) -> (String, Vec<(String, Value)>) {
    let mut calls = Vec::new();
    let mut rest = String::new();
    let bytes = text.as_bytes();
    let (mut i, mut copied) = (0, 0);
    while i < bytes.len() {
        if bytes[i] != b'{' {
            i += 1;
            continue;
        }
        // Find the matching close brace, respecting strings.
        let (mut depth, mut in_str, mut esc, mut end) = (0i32, false, false, None);
        for (j, &b) in bytes.iter().enumerate().skip(i) {
            if in_str {
                match b {
                    _ if esc => esc = false,
                    b'\\' => esc = true,
                    b'"' => in_str = false,
                    _ => {}
                }
                continue;
            }
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(j + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(end) = end else { break };
        let call = serde_json::from_str::<Value>(&text[i..end]).ok().and_then(|v| {
            let name = v["name"].as_str().filter(|n| offered.contains(n))?.to_string();
            let args = v.get("arguments").or_else(|| v.get("parameters")).cloned().unwrap_or(json!({}));
            let args = match args {
                Value::String(s) => serde_json::from_str(&s).unwrap_or(Value::String(s)),
                other => other,
            };
            Some((name, args))
        });
        match call {
            Some(c) => {
                rest.push_str(&text[copied..i]);
                copied = end;
                calls.push(c);
                i = end;
            }
            None => i += 1,
        }
    }
    rest.push_str(&text[copied..]);
    let rest = rest.replace("<tool_call>", "").replace("</tool_call>", "").replace("```json", "").replace("```", "");
    (rest, calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_json_tool_calls_from_text() {
        let t = "Let me look.\n```json\n{\"name\": \"read\", \"arguments\": {\"path\": \"a}.go\"}}\n```";
        let (rest, calls) = extract_text_tool_calls(t, &["read"]);
        assert_eq!(calls, vec![("read".to_string(), json!({"path": "a}.go"}))]);
        assert_eq!(rest.trim(), "Let me look.");
        let (_, none) = extract_text_tool_calls("{\"name\": \"rm_rf\", \"arguments\": {}}", &["read"]);
        assert!(none.is_empty(), "only offered tools are recovered");
        let (_, two) = extract_text_tool_calls("<tool_call>{\"name\":\"a\",\"arguments\":\"{}\"}</tool_call> {\"name\":\"b\",\"arguments\":{}}", &["a", "b"]);
        assert_eq!(two.len(), 2);
    }
}
