use std::io::Read as _;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde_json::{json, Value};

use super::{opt_u64, str_arg, truncate, Tool, ToolCtx, MAX_OUTPUT_CHARS};
use crate::provider::ToolSpec;

const DEFAULT_TIMEOUT_SECS: u64 = 120;

pub struct Bash;

impl Tool for Bash {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "bash".into(),
            description: "Run a shell command with bash in the working directory and return \
                its exit code, stdout and stderr. Each call is a fresh shell: cd and \
                exported variables do not persist between calls."
                .into(),
            schema: json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "The command to run." },
                    "timeout_secs": { "type": "integer", "description": "Kill the command after this many seconds. Default 120." }
                },
                "required": ["command"]
            }),
        }
    }

    fn needs_approval(&self) -> bool {
        true
    }

    fn run(&self, input: &Value, ctx: &ToolCtx) -> Result<String> {
        let command = str_arg(input, "command")?;
        let timeout = Duration::from_secs(opt_u64(input, "timeout_secs").unwrap_or(DEFAULT_TIMEOUT_SECS));

        let mut child = Command::new("bash")
            .arg("-c")
            .arg(command)
            .current_dir(&ctx.cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("spawning bash")?;

        // Drain pipes on threads so a chatty process can't block on a full pipe.
        let mut so = child.stdout.take().unwrap();
        let mut se = child.stderr.take().unwrap();
        let out_t = thread::spawn(move || {
            let mut b = Vec::new();
            let _ = so.read_to_end(&mut b);
            b
        });
        let err_t = thread::spawn(move || {
            let mut b = Vec::new();
            let _ = se.read_to_end(&mut b);
            b
        });

        let start = Instant::now();
        let mut timed_out = false;
        let status = loop {
            if let Some(s) = child.try_wait()? {
                break Some(s);
            }
            if start.elapsed() >= timeout {
                let _ = child.kill();
                let _ = child.wait();
                timed_out = true;
                break None;
            }
            thread::sleep(Duration::from_millis(50));
        };

        // A killed shell's background children may hold the pipes open; don't
        // wait on the reader threads forever in that case.
        let stdout = if timed_out { Vec::new() } else { out_t.join().unwrap_or_default() };
        let stderr = if timed_out { Vec::new() } else { err_t.join().unwrap_or_default() };

        let mut out = String::new();
        match status {
            Some(s) => out.push_str(&format!("exit code: {}\n", s.code().map_or("signal".into(), |c| c.to_string()))),
            None => out.push_str(&format!("timed out after {}s and was killed\n", timeout.as_secs())),
        }
        let stdout = String::from_utf8_lossy(&stdout);
        let stderr = String::from_utf8_lossy(&stderr);
        if !stdout.is_empty() {
            out.push_str(&format!("<stdout>\n{stdout}</stdout>\n"));
        }
        if !stderr.is_empty() {
            out.push_str(&format!("<stderr>\n{stderr}</stderr>\n"));
        }
        Ok(truncate(out, MAX_OUTPUT_CHARS))
    }
}
