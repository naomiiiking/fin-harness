use anyhow::{Context, Result};
use serde_json::{json, Value};

use super::{str_arg, Tool, ToolCtx};
use crate::provider::ToolSpec;

pub struct Write;

impl Tool for Write {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "write".into(),
            description: "Write a file, replacing it entirely if it exists. Parent \
                directories are created as needed."
                .into(),
            schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File path, absolute or relative to the working directory." },
                    "content": { "type": "string", "description": "The full file contents." }
                },
                "required": ["path", "content"]
            }),
        }
    }

    fn needs_approval(&self) -> bool {
        true
    }

    fn run(&self, input: &Value, ctx: &ToolCtx) -> Result<String> {
        let path = ctx.resolve(str_arg(input, "path")?);
        let content = str_arg(input, "content")?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let existed = path.exists();
        std::fs::write(&path, content).with_context(|| format!("writing {}", path.display()))?;
        Ok(format!(
            "{} {} ({} bytes)",
            if existed { "Overwrote" } else { "Created" },
            path.display(),
            content.len()
        ))
    }
}
