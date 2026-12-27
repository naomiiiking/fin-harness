use anyhow::{Context, Result};
use serde_json::{json, Value};

use super::{opt_u64, str_arg, truncate, Tool, ToolCtx, MAX_OUTPUT_CHARS};
use crate::provider::ToolSpec;

const DEFAULT_LIMIT: u64 = 2000;

pub struct Read;

impl Tool for Read {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "read".into(),
            description: "Read a text file. Returns lines prefixed with their 1-based line \
                number. Use offset/limit to page through large files."
                .into(),
            schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File path, absolute or relative to the working directory." },
                    "offset": { "type": "integer", "description": "1-based line to start from. Default 1." },
                    "limit": { "type": "integer", "description": "Max lines to return. Default 2000." }
                },
                "required": ["path"]
            }),
        }
    }

    fn run(&self, input: &Value, ctx: &ToolCtx) -> Result<String> {
        let path = ctx.resolve(str_arg(input, "path")?);
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        let text = String::from_utf8_lossy(&bytes);

        let offset = opt_u64(input, "offset").unwrap_or(1).max(1) as usize;
        let limit = opt_u64(input, "limit").unwrap_or(DEFAULT_LIMIT) as usize;
        let total = text.lines().count();

        let mut out: String = text
            .lines()
            .enumerate()
            .skip(offset - 1)
            .take(limit)
            .map(|(i, l)| format!("{:>6}\t{l}\n", i + 1))
            .collect();

        if total == 0 {
            out = "(empty file)".into();
        } else if offset - 1 + limit < total {
            out.push_str(&format!(
                "... ({} more lines; continue with offset={})\n",
                total - (offset - 1 + limit),
                offset + limit
            ));
        }
        Ok(truncate(out, MAX_OUTPUT_CHARS))
    }
}
