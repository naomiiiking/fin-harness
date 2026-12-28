//! Minimal MCP client: tools only (no resources, prompts or sampling), over
//! stdio (spawn a command) or streamable HTTP (POST JSON-RPC to a URL; JSON
//! or SSE responses).

use std::cell::RefCell;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::rc::Rc;
use std::time::Duration;

use anyhow::{anyhow, bail, Context as _, Result};
use serde_json::{json, Value};

use crate::provider::ToolSpec;
use crate::tools::{Tool, ToolCtx};

const PROTOCOL_VERSION: &str = "2025-06-18";

enum Transport {
    Stdio { _child: Child, stdin: ChildStdin, stdout: BufReader<ChildStdout> },
    Http { http: ureq::Agent, url: String, session: Option<String>, version: String },
}

pub struct Client {
    transport: Transport,
    next_id: u64,
    pub instructions: Option<String>,
}

impl Client {
    /// `target` is an http(s) URL, or a command to spawn (split on
    /// whitespace; no shell).
    pub fn connect(target: &str) -> Result<Self> {
        let transport = if target.starts_with("http://") || target.starts_with("https://") {
            Transport::Http {
                http: ureq::AgentBuilder::new()
                    .timeout_connect(Duration::from_secs(10))
                    .timeout_read(Duration::from_secs(900))
                    .build(),
                url: target.to_string(),
                session: None,
                version: PROTOCOL_VERSION.into(),
            }
        } else {
            let mut parts = target.split_whitespace();
            let prog = parts.next().ok_or_else(|| anyhow!("empty MCP command"))?;
            let mut child = Command::new(prog)
                .args(parts)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .with_context(|| format!("starting MCP server `{target}`"))?;
            let stdin = child.stdin.take().unwrap();
            let stdout = BufReader::new(child.stdout.take().unwrap());
            Transport::Stdio { _child: child, stdin, stdout }
        };
        let mut c = Self { transport, next_id: 1, instructions: None };

        let init = c.request("initialize", json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": { "name": "harness", "version": env!("CARGO_PKG_VERSION") },
        }))?;
        if let Transport::Http { version, .. } = &mut c.transport {
            if let Some(v) = init["protocolVersion"].as_str() {
                *version = v.to_string();
            }
        }
        c.instructions = init["instructions"].as_str().filter(|s| !s.is_empty()).map(String::from);
        c.notify("notifications/initialized")?;
        Ok(c)
    }

    fn notify(&mut self, method: &str) -> Result<()> {
        let msg = json!({ "jsonrpc": "2.0", "method": method });
        match &mut self.transport {
            Transport::Stdio { stdin, .. } => {
                writeln!(stdin, "{msg}")?;
                stdin.flush()?;
            }
            Transport::Http { http, url, session, version } => {
                let mut req = http.post(url).set("Accept", "application/json, text/event-stream")
                    .set("MCP-Protocol-Version", version);
                if let Some(s) = session {
                    req = req.set("Mcp-Session-Id", s);
                }
                req.send_json(msg).map_err(|e| anyhow!("MCP notify {method}: {e}"))?;
            }
        }
        Ok(())
    }

    fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id;
        self.next_id += 1;
        let msg = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        let reply = match &mut self.transport {
            Transport::Stdio { stdin, stdout, .. } => {
                writeln!(stdin, "{msg}")?;
                stdin.flush()?;
                loop {
                    let mut line = String::new();
                    if stdout.read_line(&mut line)? == 0 {
                        bail!("MCP server exited during `{method}`");
                    }
                    match serde_json::from_str::<Value>(&line) {
                        Ok(m) if m["id"].as_u64() == Some(id) => break m,
                        _ => continue, // notifications / server->client requests are ignored
                    }
                }
            }
            Transport::Http { http, url, session, version } => {
                let mut req = http.post(url).set("Accept", "application/json, text/event-stream")
                    .set("MCP-Protocol-Version", version);
                if let Some(s) = session {
                    req = req.set("Mcp-Session-Id", s);
                }
                let resp = match req.send_json(&msg) {
                    Ok(r) => r,
                    Err(ureq::Error::Status(code, r)) => {
                        bail!("MCP `{method}`: HTTP {code} {}", r.into_string().unwrap_or_default())
                    }
                    Err(e) => bail!("MCP `{method}` to {url}: {e}"),
                };
                if let Some(s) = resp.header("Mcp-Session-Id") {
                    *session = Some(s.to_string());
                }
                let is_sse = resp.content_type() == "text/event-stream";
                let body = resp.into_string()?;
                if is_sse {
                    // Take the `data:` event that answers our id.
                    body.lines()
                        .filter_map(|l| l.strip_prefix("data:"))
                        .filter_map(|d| serde_json::from_str::<Value>(d.trim()).ok())
                        .find(|m| m["id"].as_u64() == Some(id))
                        .ok_or_else(|| anyhow!("no response to `{method}` in event stream"))?
                } else {
                    serde_json::from_str(&body).with_context(|| format!("MCP `{method}`: bad JSON"))?
                }
            }
        };
        if let Some(err) = reply.get("error") {
            bail!("MCP `{method}` failed: {}", err["message"].as_str().unwrap_or("unknown error"));
        }
        Ok(reply["result"].clone())
    }

    /// Wrap every tool the server lists as a harness `Tool`.
    pub fn into_tools(self) -> Result<(Option<String>, Vec<Box<dyn Tool>>)> {
        let shared = Rc::new(RefCell::new(self));
        let listed = shared.borrow_mut().request("tools/list", json!({}))?;
        let tools = listed["tools"]
            .as_array()
            .ok_or_else(|| anyhow!("tools/list returned no tools array"))?
            .iter()
            .map(|t| {
                Box::new(McpTool {
                    client: shared.clone(),
                    spec: ToolSpec {
                        name: t["name"].as_str().unwrap_or_default().to_string(),
                        description: t["description"].as_str().unwrap_or_default().to_string(),
                        schema: t.get("inputSchema").cloned().unwrap_or(json!({"type": "object"})),
                    },
                    last_meta: RefCell::new(None),
                }) as Box<dyn Tool>
            })
            .collect();
        let instructions = shared.borrow().instructions.clone();
        Ok((instructions, tools))
    }
}

struct McpTool {
    client: Rc<RefCell<Client>>,
    spec: ToolSpec,
    last_meta: RefCell<Option<Value>>,
}

impl Tool for McpTool {
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    fn run(&self, input: &Value, _ctx: &ToolCtx) -> Result<String> {
        let r = self
            .client
            .borrow_mut()
            .request("tools/call", json!({ "name": self.spec.name, "arguments": input }))?;
        *self.last_meta.borrow_mut() = r.get("_meta").cloned();
        let text: String = r["content"]
            .as_array()
            .map(|parts| parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n"))
            .unwrap_or_default();
        if r["isError"].as_bool() == Some(true) {
            bail!("{text}");
        }
        Ok(crate::tools::truncate(text, crate::tools::MAX_OUTPUT_CHARS))
    }

    fn last_meta(&self) -> Option<Value> {
        self.last_meta.borrow_mut().take()
    }
}
