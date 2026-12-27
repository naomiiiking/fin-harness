//! The agent loop: ask the model, run any tool calls it makes, feed the
//! results back, repeat until it answers without calling a tool.

use std::io::{self, BufRead, Write};

use anyhow::Result;
use serde_json::Value;

use crate::context::Context;
use crate::message::{Block, Message, Role};
use crate::provider::{Provider, Request, StopReason, ToolSpec};
use crate::tools::{Registry, ToolCtx};

pub struct AgentConfig {
    pub system: String,
    pub max_turns: usize,
    pub max_tokens: u32,
    pub auto_approve: bool,
}

pub struct Agent {
    provider: Box<dyn Provider>,
    tools: Registry,
    specs: Vec<ToolSpec>,
    tool_ctx: ToolCtx,
    pub context: Context,
    config: AgentConfig,
}

const DIM: &str = "\x1b[2m";
const YELLOW: &str = "\x1b[33m";
const RESET: &str = "\x1b[0m";

impl Agent {
    pub fn new(provider: Box<dyn Provider>, tools: Registry, tool_ctx: ToolCtx, config: AgentConfig) -> Self {
        // Computed once so the tool list is byte-identical on every request
        // (keeps provider-side prompt caches valid).
        let specs = tools.specs();
        Self { provider, tools, specs, tool_ctx, context: Context::default(), config }
    }

    pub fn provider(&self) -> &dyn Provider {
        self.provider.as_ref()
    }

    /// Run one user prompt to completion. Returns the final assistant text.
    pub fn run(&mut self, prompt: &str) -> Result<String> {
        let start_len = self.context.len();
        self.context.push(Message::user_text(prompt));

        let result = self.run_loop();
        if result.is_err() {
            // Leave history as it was so the next prompt starts from a valid state.
            self.context.truncate(start_len);
        }
        result
    }

    fn run_loop(&mut self) -> Result<String> {
        for _ in 0..self.config.max_turns {
            self.context.prepare();
            let resp = self.provider.complete(&Request {
                system: &self.config.system,
                messages: self.context.messages(),
                tools: &self.specs,
                max_tokens: self.config.max_tokens,
            })?;
            self.context.record_usage(resp.usage);

            let text = resp.message.text();
            if !text.is_empty() {
                println!("{text}");
            }
            let calls = resp.message.tool_calls();
            self.context.push(resp.message);

            // A reply cut off by max_tokens or refused can hold an incomplete
            // tool call, so run none. Otherwise go by the presence of tool
            // calls: some OpenAI-compatible servers report "stop" with them.
            let truncated = matches!(resp.stop, StopReason::MaxTokens | StopReason::Refusal);
            if calls.is_empty() || truncated {
                match resp.stop {
                    StopReason::MaxTokens => eprintln!("{YELLOW}[stopped: hit max_tokens]{RESET}"),
                    StopReason::Refusal => eprintln!("{YELLOW}[stopped: model refused]{RESET}"),
                    StopReason::Other(r) if !r.is_empty() => eprintln!("{YELLOW}[stopped: {r}]{RESET}"),
                    _ => {}
                }
                return Ok(text);
            }

            // All results go back in a single user message.
            let results = calls
                .into_iter()
                .map(|(id, name, input)| self.execute(id, &name, &input))
                .collect();
            self.context.push(Message { role: Role::User, content: results });
        }
        eprintln!("{YELLOW}[stopped: reached max turns ({})]{RESET}", self.config.max_turns);
        Ok(String::new())
    }

    fn execute(&self, id: String, name: &str, input: &Value) -> Block {
        eprintln!("{DIM}→ {name} {}{RESET}", preview(&input.to_string(), 200));

        let outcome = match self.tools.get(name) {
            None => Err(format!("unknown tool `{name}`")),
            Some(_) if !input.is_object() => Err(format!("tool input must be a JSON object, got: {input}")),
            Some(tool) => {
                if tool.needs_approval() && !self.config.auto_approve && !approve(name, input) {
                    Err("the user declined to run this tool call".into())
                } else {
                    tool.run(input, &self.tool_ctx).map_err(|e| format!("{e:#}"))
                }
            }
        };

        let (content, is_error) = match outcome {
            Ok(s) => (s, false),
            Err(e) => (e, true),
        };
        let marker = if is_error { "✗" } else { "←" };
        eprintln!("{DIM}{marker} {}{RESET}", preview(&content, 300));
        Block::ToolResult { id, content, is_error }
    }
}

fn approve(name: &str, input: &Value) -> bool {
    let detail = match name {
        "bash" => input["command"].as_str().unwrap_or_default().to_string(),
        "write" => format!("write {}", input["path"].as_str().unwrap_or_default()),
        _ => input.to_string(),
    };
    eprint!("{YELLOW}Allow {name}: {detail}\n[y/N] {RESET}");
    let _ = io::stderr().flush();
    let mut line = String::new();
    if io::stdin().lock().read_line(&mut line).is_err() {
        return false;
    }
    matches!(line.trim().to_lowercase().as_str(), "y" | "yes")
}

fn preview(s: &str, max: usize) -> String {
    let one_line = s.replace('\n', " ⏎ ");
    if one_line.chars().count() > max {
        format!("{}…", one_line.chars().take(max).collect::<String>())
    } else {
        one_line
    }
}
