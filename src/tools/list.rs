use std::path::Path;

use anyhow::{Context, Result};
use serde_json::{json, Value};

use super::{opt_u64, Tool, ToolCtx};
use crate::provider::ToolSpec;

const MAX_ENTRIES: usize = 1000;
const SKIP_DIRS: &[&str] = &[".git", "target", "node_modules", ".venv", "__pycache__"];

pub struct List;

impl Tool for List {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "list".into(),
            description: "List a directory as an indented tree. Directories end with '/'. \
                Skips .git, target, node_modules and similar."
                .into(),
            schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Directory to list. Default: working directory." },
                    "depth": { "type": "integer", "description": "How many levels to descend. Default 2." }
                }
            }),
        }
    }

    fn run(&self, input: &Value, ctx: &ToolCtx) -> Result<String> {
        let root = ctx.resolve(input["path"].as_str().unwrap_or("."));
        let depth = opt_u64(input, "depth").unwrap_or(2) as usize;
        let mut out = format!("{}/\n", root.display());
        let mut count = 0;
        walk(&root, 1, depth, &mut out, &mut count)?;
        if count >= MAX_ENTRIES {
            out.push_str(&format!("... (stopped at {MAX_ENTRIES} entries)\n"));
        }
        Ok(out)
    }
}

fn walk(dir: &Path, level: usize, max: usize, out: &mut String, count: &mut usize) -> Result<()> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("listing {}", dir.display()))?
        .filter_map(|e| e.ok())
        .collect();
    entries.sort_by_key(|e| e.file_name());

    for e in entries {
        if *count >= MAX_ENTRIES {
            return Ok(());
        }
        *count += 1;
        let name = e.file_name().to_string_lossy().to_string();
        let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
        let indent = "  ".repeat(level);
        if is_dir {
            out.push_str(&format!("{indent}{name}/\n"));
            if level < max && !SKIP_DIRS.contains(&name.as_str()) {
                // Unreadable subdirectories shouldn't abort the whole listing.
                let _ = walk(&e.path(), level + 1, max, out, count);
            }
        } else {
            out.push_str(&format!("{indent}{name}\n"));
        }
    }
    Ok(())
}
