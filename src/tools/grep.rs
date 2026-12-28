//! Regex search across files (respects .gitignore), like `rg`.

use anyhow::{Context, Result};
use serde_json::{json, Value};

use super::{str_arg, truncate, Tool, ToolCtx, MAX_OUTPUT_CHARS};
use crate::provider::ToolSpec;

const MAX_MATCHES: usize = 300;
const MAX_LINE_CHARS: usize = 300;

pub struct Grep;

impl Tool for Grep {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "grep".into(),
            description: "Search file contents with a regular expression (Rust regex syntax), \
                skipping files ignored by .gitignore. Returns `path:line: text` for each matching \
                line, or with files_only just the matching paths. Use glob to restrict file types."
                .into(),
            schema: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "Regular expression to search for." },
                    "path": { "type": "string", "description": "File or directory to search. Default: working directory." },
                    "glob": { "type": "string", "description": "Only files matching this glob, e.g. \"*.py\" or \"mineru/**/*.py\"." },
                    "case_insensitive": { "type": "boolean", "description": "Ignore case. Default false." },
                    "files_only": { "type": "boolean", "description": "Return matching file paths only. Default false." }
                },
                "required": ["pattern"]
            }),
        }
    }

    fn run(&self, input: &Value, ctx: &ToolCtx) -> Result<String> {
        let re = regex::RegexBuilder::new(str_arg(input, "pattern")?)
            .case_insensitive(input["case_insensitive"].as_bool().unwrap_or(false))
            .build()
            .context("invalid regex")?;
        let root = ctx.resolve(input["path"].as_str().unwrap_or("."));
        let files_only = input["files_only"].as_bool().unwrap_or(false);
        let glob = match input["glob"].as_str().filter(|g| !g.is_empty()) {
            Some(g) => Some(super::glob::matcher(g)?),
            None => None,
        };

        let mut out = String::new();
        let mut matches = 0usize;
        'walk: for entry in ignore::WalkBuilder::new(&root).build().filter_map(|e| e.ok()) {
            if !entry.file_type().is_some_and(|t| t.is_file()) {
                continue;
            }
            let rel = super::glob::display_path(entry.path(), &ctx.cwd);
            if let Some(g) = &glob {
                if !super::glob::matches(g, &rel) {
                    continue;
                }
            }
            let Ok(text) = std::fs::read_to_string(entry.path()) else { continue }; // binary/unreadable
            let mut hit = false;
            for (i, line) in text.lines().enumerate() {
                if !re.is_match(line) {
                    continue;
                }
                hit = true;
                if files_only {
                    break;
                }
                let shown: String = line.chars().take(MAX_LINE_CHARS).collect();
                out += &format!("{rel}:{}: {}\n", i + 1, shown.trim_end());
                matches += 1;
                if matches >= MAX_MATCHES {
                    out += &format!("... (stopped at {MAX_MATCHES} matches; narrow the pattern or path)\n");
                    break 'walk;
                }
            }
            if hit && files_only {
                out += &format!("{rel}\n");
            }
        }
        if out.is_empty() {
            return Ok("No matches.".into());
        }
        Ok(truncate(out, MAX_OUTPUT_CHARS))
    }
}
