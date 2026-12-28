use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use super::{str_arg, Tool, ToolCtx};
use crate::provider::ToolSpec;

pub struct Edit;

impl Tool for Edit {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "edit".into(),
            description: "Replace exact text in an existing file. old_text must match the file \
                exactly, including whitespace and without the line numbers that read adds, and \
                must occur exactly once unless replace_all is set. Prefer this to write for \
                changing part of a file."
                .into(),
            schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File path, absolute or relative to the working directory." },
                    "old_text": { "type": "string", "description": "The exact text to replace. Include enough surrounding text to make it unique." },
                    "new_text": { "type": "string", "description": "The replacement text. Empty deletes old_text." },
                    "replace_all": { "type": "boolean", "description": "Replace every occurrence. Default false." }
                },
                "required": ["path", "old_text", "new_text"]
            }),
        }
    }

    fn needs_approval(&self) -> bool {
        true
    }

    fn run(&self, input: &Value, ctx: &ToolCtx) -> Result<String> {
        let path = ctx.resolve(str_arg(input, "path")?);
        let old = str_arg(input, "old_text")?;
        let new = str_arg(input, "new_text")?;
        let replace_all = input["replace_all"].as_bool().unwrap_or(false);
        if old.is_empty() {
            bail!("old_text must not be empty");
        }
        if old == new {
            bail!("old_text and new_text are identical");
        }

        // Strict UTF-8: a lossy read would corrupt the rest of the file on write.
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let count = text.matches(old).count();
        if count == 0 {
            bail!("old_text not found in {}", path.display());
        }
        if count > 1 && !replace_all {
            bail!(
                "old_text occurs {count} times in {}; add surrounding text to make it unique, or set replace_all",
                path.display()
            );
        }
        std::fs::write(&path, text.replace(old, new))
            .with_context(|| format!("writing {}", path.display()))?;
        Ok(format!(
            "Edited {} ({count} replacement{})",
            path.display(),
            if count == 1 { "" } else { "s" }
        ))
    }
}
