//! OpenAI-compatible Chat Completions adapter. Covers OpenAI itself plus the
//! many servers that speak the same protocol: Ollama, OpenRouter, vLLM,
//! LM Studio, llama.cpp server, Together, Groq, etc. (point --base-url at them).

use anyhow::{anyhow, Result};
use serde_json::{json, Value};

use super::{http_agent, post_json, Provider, Request, Response, StopReason, Usage};
use crate::message::{Block, Message, Role};

pub struct OpenAiCompat {
    http: ureq::Agent,
    api_key: Option<String>,
    model: String,
    base_url: String,
}

impl OpenAiCompat {
    pub fn new(model: String, base_url: Option<String>, api_key: Option<String>) -> Self {
        Self {
            http: http_agent(),
            api_key,
            model,
            base_url: base_url
                .unwrap_or_else(|| "https://api.openai.com/v1".into())
                .trim_end_matches('/')
                .to_string(),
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
        "openai"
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

        let stop = match choice["finish_reason"].as_str().unwrap_or("") {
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
