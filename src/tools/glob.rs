//! Find files by glob pattern (respects .gitignore).

use std::path::Path;

use anyhow::{Context, Result};
use serde_json::{json, Value};

use super::{str_arg, Tool, ToolCtx};
use crate::provider::ToolSpec;

const MAX_PATHS: usize = 500;

pub struct Glob;

/// A pattern without a `/` matches the file name at any depth (`*.py`).
pub fn matcher(pattern: &str) -> Result<globset::GlobMatcher> {
    let p = if pattern.contains('/') { pattern.to_string() } else { format!("**/{pattern}") };
    Ok(globset::Glob::new(&p).with_context(|| format!("invalid glob `{pattern}`"))?.compile_matcher())
}

pub fn matches(m: &globset::GlobMatcher, rel: &str) -> bool {
    m.is_match(rel)
}

/// Path relative to the working directory when inside it, else absolute.
pub fn display_path(p: &Path, cwd: &Path) -> String {
    p.strip_prefix(cwd).unwrap_or(p).to_string_lossy().trim_start_matches("./").to_string()
}

impl Tool for Glob {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "glob".into(),
            description: "Find files whose path matches a glob pattern, e.g. \"**/*.py\" or \
                \"mineru/backend/**/*.py\" (a pattern without '/' matches file names at any \
                depth). Skips files ignored by .gitignore. Returns sorted paths."
                .into(),
            schema: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "Glob pattern." },
                    "path": { "type": "string", "description": "Directory to search. Default: working directory." }
                },
                "required": ["pattern"]
            }),
        }
    }

    fn run(&self, input: &Value, ctx: &ToolCtx) -> Result<String> {
        let m = matcher(str_arg(input, "pattern")?)?;
        let root = ctx.resolve(input["path"].as_str().unwrap_or("."));
        let mut paths: Vec<String> = ignore::WalkBuilder::new(&root)
            .build()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().is_some_and(|t| t.is_file()))
            .map(|e| display_path(e.path(), &ctx.cwd))
            .filter(|rel| matches(&m, rel))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Ok("No files match.".into());
        }
        let total = paths.len();
        paths.truncate(MAX_PATHS);
        let mut out = paths.join("\n");
        if total > MAX_PATHS {
            out += &format!("\n... ({} more; narrow the pattern)", total - MAX_PATHS);
        }
        Ok(out)
    }
}
