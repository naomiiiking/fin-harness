//! Tool trait + registry. A tool describes itself (name, description, JSON
//! Schema) and runs against a JSON input, returning text for the model.

mod bash;
mod list;
mod read;
mod write;

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Result};
use serde_json::Value;

use crate::provider::ToolSpec;

/// Largest tool output (in chars) handed back to the model.
pub const MAX_OUTPUT_CHARS: usize = 30_000;

pub struct ToolCtx {
    pub cwd: PathBuf,
}

impl ToolCtx {
    /// Resolve a model-supplied path relative to the working directory.
    pub fn resolve(&self, p: &str) -> PathBuf {
        let path = Path::new(p);
        if p.is_empty() || p == "." {
            self.cwd.clone()
        } else if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.cwd.join(path)
        }
    }
}

pub trait Tool {
    fn spec(&self) -> ToolSpec;
    /// Whether the user must approve each call (unless running with --yes).
    fn needs_approval(&self) -> bool {
        false
    }
    fn run(&self, input: &Value, ctx: &ToolCtx) -> Result<String>;
}

pub struct Registry {
    tools: Vec<Box<dyn Tool>>,
}

impl Registry {
    pub fn default_tools() -> Self {
        Self {
            tools: vec![
                Box::new(read::Read),
                Box::new(write::Write),
                Box::new(list::List),
                Box::new(bash::Bash),
            ],
        }
    }

    pub fn specs(&self) -> Vec<ToolSpec> {
        self.tools.iter().map(|t| t.spec()).collect()
    }

    pub fn get(&self, name: &str) -> Option<&dyn Tool> {
        self.tools
            .iter()
            .find(|t| t.spec().name == name)
            .map(|t| t.as_ref())
    }
}

// ---- helpers shared by tools ----

pub fn str_arg<'a>(input: &'a Value, key: &str) -> Result<&'a str> {
    input[key]
        .as_str()
        .ok_or_else(|| anyhow!("missing required string argument `{key}`"))
}

pub fn opt_u64(input: &Value, key: &str) -> Option<u64> {
    input[key].as_u64()
}

/// Keep the head and tail of long output so the model sees both the start and
/// the end (where errors usually are).
pub fn truncate(s: String, max: usize) -> String {
    let count = s.chars().count();
    if count <= max {
        return s;
    }
    let half = max / 2;
    let head: String = s.chars().take(half).collect();
    let tail: String = s.chars().skip(count - half).collect();
    format!(
        "{head}\n\n... [{} chars truncated] ...\n\n{tail}",
        count - max
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ctx() -> (ToolCtx, PathBuf) {
        let dir = std::env::temp_dir().join(format!("harness-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        (ToolCtx { cwd: dir.clone() }, dir)
    }

    #[test]
    fn truncate_keeps_head_and_tail() {
        let s = format!("{}{}", "a".repeat(100), "z".repeat(100));
        let t = truncate(s, 20);
        assert!(t.starts_with("aaaaaaaaaa\n") && t.ends_with("\nzzzzzzzzzz"));
        assert!(t.contains("180 chars truncated"));
    }

    #[test]
    fn write_then_read_with_paging() {
        let (ctx, _) = ctx();
        let reg = Registry::default_tools();
        let body = (1..=10).map(|i| format!("line {i}\n")).collect::<String>();
        reg.get("write").unwrap().run(&json!({"path": "a/b.txt", "content": body}), &ctx).unwrap();
        let out = reg.get("read").unwrap().run(&json!({"path": "a/b.txt", "offset": 3, "limit": 2}), &ctx).unwrap();
        assert!(out.contains("     3\tline 3") && out.contains("     4\tline 4"));
        assert!(!out.contains("line 5\n     "));
        assert!(out.contains("6 more lines; continue with offset=5"));
    }

    #[test]
    fn bash_reports_exit_code_and_times_out() {
        let (ctx, _) = ctx();
        let bash = Registry::default_tools();
        let bash = bash.get("bash").unwrap();
        let out = bash.run(&json!({"command": "echo hi; exit 7"}), &ctx).unwrap();
        assert!(out.starts_with("exit code: 7") && out.contains("hi"));
        let start = std::time::Instant::now();
        let out = bash.run(&json!({"command": "sleep 30", "timeout_secs": 1}), &ctx).unwrap();
        assert!(out.contains("timed out after 1s"));
        assert!(start.elapsed().as_secs() < 5);
    }
}
