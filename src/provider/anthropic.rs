//! Claude via the official Anthropic Rust SDK (`anthropic` crate).
//!
//! Credentials come from `Client::from_env()`: ANTHROPIC_API_KEY or
//! ANTHROPIC_AUTH_TOKEN if set, otherwise the profile `ant auth login` saved.
//!
//! The harness's neutral messages are converted to and from the SDK's typed
//! request/response values via serde, which keeps provider-specific blocks
//! (thinking, fallback markers, ...) byte-identical on the way back in.

use anyhow::{anyhow, Context as _, Result};
use anthropic::types::beta::messages::{
    BetaFallbacksParam, BetaMessageParam, BetaOutputConfig, BetaToolUnion, MessageCreateParams,
};
use anthropic::types::models::{ModelInfoLifecycle, ModelListParams};
use anthropic::Client;
use serde_json::{json, Value};

use super::{Provider, Request, Response, StopReason, Usage};
use crate::message::{Block, Message, Role};

const PROVIDER: &str = "anthropic";

pub struct Anthropic {
    rt: tokio::runtime::Runtime,
    client: Client,
    model: String,
    effort: Option<String>,
}

impl Anthropic {
    pub fn new(model: String, effort: Option<String>) -> Result<Self> {
        let client = Client::from_env().map_err(|e| {
            anyhow!("{e}\n\nSign in with `ant auth login` (or set ANTHROPIC_API_KEY).")
        })?;
        // The SDK is async; the harness loop is sync, so drive it on a small
        // private runtime. If the loop goes async later, drop this.
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        Ok(Self { rt, client, model, effort })
    }

    /// Models this account can use, newest first.
    pub fn list_models(&self) -> Result<Vec<String>> {
        let page = self
            .rt
            .block_on(async { self.client.models().list(ModelListParams::new().limit(1000)).await })
            .map_err(|e| anyhow!("can't list Anthropic models: {e}"))?;
        Ok(page
            .data
            .iter()
            .filter(|m| m.lifecycle != ModelInfoLifecycle::Retired)
            .map(|m| m.id.clone())
            .collect())
    }

    /// Check that a model exists, resolving an alias to its full id.
    pub fn resolve_model(&self, name: &str) -> Result<String> {
        self.rt
            .block_on(async { self.client.models().retrieve(name).await })
            .map(|m| m.id.clone())
            .map_err(|e| anyhow!("can't use Anthropic model `{name}`: {e}"))
    }

    /// Server-side refusal fallback is only accepted by the Claude 5.x line.
    fn supports_fallbacks(&self) -> bool {
        ["claude-opus-5", "claude-fable-5-", "claude-sonnet-5-5", "claude-sonnet-5-6"]
            .iter()
            .any(|p| self.model.starts_with(p))
    }

    fn encode_block(b: &Block) -> Option<Value> {
        Some(match b {
            Block::Text { text } if text.is_empty() => return None, // API rejects empty text
            Block::Text { text } => json!({ "type": "text", "text": text }),
            Block::ToolCall { id, name, input } => {
                json!({ "type": "tool_use", "id": id, "name": name, "input": input })
            }
            Block::ToolResult { id, content, is_error } => json!({
                "type": "tool_result",
                "tool_use_id": id,
                "content": content,
                "is_error": is_error,
            }),
            // Thinking blocks etc. must go back unchanged.
            Block::Opaque { provider, raw } if provider == PROVIDER => raw.clone(),
            Block::Opaque { .. } => return None,
        })
    }

    fn decode_block(v: &Value) -> Block {
        match v["type"].as_str() {
            Some("text") => Block::Text {
                text: v["text"].as_str().unwrap_or_default().to_string(),
            },
            Some("tool_use") => Block::ToolCall {
                id: v["id"].as_str().unwrap_or_default().to_string(),
                name: v["name"].as_str().unwrap_or_default().to_string(),
                input: v["input"].clone(),
            },
            _ => Block::Opaque { provider: PROVIDER.into(), raw: v.clone() },
        }
    }

    /// If the server switched models after a refusal, the thinking and tool
    /// calls before the `fallback` block came from the model that refused:
    /// drop them, keep the fallback block and everything after it.
    fn strip_refused_prefix(blocks: Vec<Value>) -> Vec<Value> {
        match blocks.iter().rposition(|b| b["type"] == "fallback") {
            Some(i) => blocks
                .into_iter()
                .enumerate()
                .filter(|(j, b)| {
                    *j >= i || !matches!(b["type"].as_str(), Some("thinking" | "redacted_thinking" | "tool_use"))
                })
                .map(|(_, b)| b)
                .collect(),
            None => blocks,
        }
    }
}

impl Provider for Anthropic {
    fn name(&self) -> &str {
        PROVIDER
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn complete(&self, req: &Request) -> Result<Response> {
        let messages: Vec<BetaMessageParam> = req
            .messages
            .iter()
            .map(|m| {
                let v = json!({
                    "role": match m.role { Role::User => "user", Role::Assistant => "assistant" },
                    "content": m.content.iter().filter_map(Self::encode_block).collect::<Vec<_>>(),
                });
                serde_json::from_value(v).context("converting message for the SDK")
            })
            .collect::<Result<_>>()?;

        let tools: Vec<BetaToolUnion> = req
            .tools
            .iter()
            .map(|t| {
                let v = json!({ "name": t.name, "description": t.description, "input_schema": t.schema });
                serde_json::from_value(v).with_context(|| format!("converting tool `{}`", t.name))
            })
            .collect::<Result<_>>()?;

        let mut params = MessageCreateParams::new(self.model.clone(), messages, req.max_tokens as _)
            .system(req.system)
            .tools(tools);
        if let Some(effort) = &self.effort {
            let cfg: BetaOutputConfig = serde_json::from_value(json!({ "effort": effort }))
                .with_context(|| format!("invalid effort `{effort}`"))?;
            params = params.output_config(cfg);
        }
        if self.supports_fallbacks() {
            params = params
                .add_beta("server-side-fallback-2026-07-01")
                .fallbacks(BetaFallbacksParam::Default);
        }

        let msg = self
            .rt
            .block_on(async { self.client.beta().messages().create(params).await })
            .map_err(|e| anyhow!("{e}"))?;

        let blocks = match serde_json::to_value(&msg.content)? {
            Value::Array(a) => a,
            other => return Err(anyhow!("unexpected content: {other}")),
        };
        let content = Self::strip_refused_prefix(blocks)
            .iter()
            .map(Self::decode_block)
            .filter(|b| !matches!(b, Block::Text { text } if text.is_empty()))
            .collect();

        let stop = match serde_json::to_value(&msg.stop_reason)?.as_str().unwrap_or("") {
            "end_turn" | "stop_sequence" => StopReason::EndTurn,
            "tool_use" => StopReason::ToolUse,
            "max_tokens" => StopReason::MaxTokens,
            "refusal" => StopReason::Refusal,
            other => StopReason::Other(other.to_string()),
        };

        let u = serde_json::to_value(&msg.usage)?;
        let n = |k: &str| u[k].as_u64().unwrap_or(0);
        let usage = Usage {
            input_tokens: n("input_tokens") + n("cache_read_input_tokens") + n("cache_creation_input_tokens"),
            output_tokens: n("output_tokens"),
        };

        Ok(Response {
            message: Message { role: Role::Assistant, content },
            stop,
            usage,
        })
    }
}
