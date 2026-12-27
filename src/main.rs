mod agent;
mod context;
mod message;
mod provider;
mod tools;

use std::io::{self, BufRead, Write};

use anyhow::{anyhow, bail, Result};

use agent::{Agent, AgentConfig};
use provider::{anthropic::Anthropic, openai::OpenAiCompat, Provider};
use tools::{Registry, ToolCtx};

const USAGE: &str = "\
harness — a small model-agnostic agent

USAGE:
    harness [OPTIONS] [PROMPT...]

    With a PROMPT, runs it once and exits. Without one, starts a REPL.

OPTIONS:
    -p, --provider <NAME>   anthropic (default, official Rust SDK) | openai
                            (any OpenAI-compatible server) [env HARNESS_PROVIDER]
    -m, --model <ID>        Model id [env HARNESS_MODEL; anthropic default
                            claude-opus-5-6, required for openai]
        --base-url <URL>    API base URL for the openai provider
                            [env HARNESS_BASE_URL]
        --effort <LEVEL>    Anthropic effort: low|medium|high|xhigh|max
        --max-turns <N>     Max model calls per prompt [default 50]
        --max-tokens <N>    Max output tokens per call [default 16000]
    -y, --yes               Run bash/write without asking
    -h, --help              Show this help

REPL COMMANDS:
    /clear   reset the conversation     /usage   show token usage
    /exit    quit
";

struct Args {
    provider: Option<String>,
    model: Option<String>,
    base_url: Option<String>,
    effort: Option<String>,
    max_turns: usize,
    max_tokens: u32,
    yes: bool,
    prompt: Option<String>,
}

fn parse_args() -> Result<Args> {
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let mut a = Args {
        provider: env("HARNESS_PROVIDER"),
        model: env("HARNESS_MODEL"),
        base_url: env("HARNESS_BASE_URL"),
        effort: None,
        max_turns: 50,
        max_tokens: 16_000,
        yes: false,
        prompt: None,
    };
    let mut rest = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut val = || it.next().ok_or_else(|| anyhow!("{arg} needs a value"));
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            "-p" | "--provider" => a.provider = Some(val()?),
            "-m" | "--model" => a.model = Some(val()?),
            "--base-url" => a.base_url = Some(val()?),
            "--effort" => a.effort = Some(val()?),
            "--max-turns" => a.max_turns = val()?.parse()?,
            "--max-tokens" => a.max_tokens = val()?.parse()?,
            "-y" | "--yes" => a.yes = true,
            s if s.starts_with('-') && rest.is_empty() => bail!("unknown option {s}\n\n{USAGE}"),
            _ => rest.push(arg),
        }
    }
    if !rest.is_empty() {
        a.prompt = Some(rest.join(" "));
    }
    Ok(a)
}

fn build_provider(a: &Args) -> Result<Box<dyn Provider>> {
    let name = a.provider.clone().unwrap_or_else(|| "anthropic".into());
    Ok(match name.as_str() {
        "anthropic" => Box::new(Anthropic::new(
            a.model.clone().unwrap_or_else(|| "claude-opus-5-6".into()),
            a.effort.clone(),
        )?),
        "openai" => {
            let model = a
                .model
                .clone()
                .ok_or_else(|| anyhow!("--model (or HARNESS_MODEL) is required for the openai provider"))?;
            // HARNESS_API_KEY lets you use a different key for a non-OpenAI server.
            let key = std::env::var("HARNESS_API_KEY")
                .or_else(|_| std::env::var("OPENAI_API_KEY"))
                .ok()
                .map(|k| k.trim().to_string())
                .filter(|k| !k.is_empty());
            Box::new(OpenAiCompat::new(model, a.base_url.clone(), key))
        }
        other => bail!("unknown provider `{other}` (expected anthropic or openai)"),
    })
}

fn system_prompt(cwd: &str) -> String {
    format!(
        "You are a capable software agent working on the user's machine.\n\
         You have tools to read, write and list files and to run bash commands. \
         Use them to investigate before answering, and to make the changes the user asks for. \
         Read a file before overwriting it. Keep answers concise.\n\n\
         Working directory: {cwd}\n\
         Platform: {}",
        std::env::consts::OS
    )
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let provider = build_provider(&args)?;
    let cwd = std::env::current_dir()?;

    let config = AgentConfig {
        system: system_prompt(&cwd.display().to_string()),
        max_turns: args.max_turns,
        max_tokens: args.max_tokens,
        auto_approve: args.yes,
    };
    let mut agent = Agent::new(provider, Registry::default_tools(), ToolCtx { cwd }, config);

    if let Some(prompt) = &args.prompt {
        agent.run(prompt)?;
        return Ok(());
    }

    eprintln!(
        "harness · {} · {} — /exit to quit",
        agent.provider().name(),
        agent.provider().model()
    );
    let stdin = io::stdin();
    loop {
        eprint!("\n> ");
        io::stderr().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break; // EOF
        }
        let line = line.trim();
        match line {
            "" => continue,
            "/exit" | "/quit" => break,
            "/clear" => {
                agent.context.clear();
                eprintln!("(conversation cleared)");
            }
            "/usage" => {
                let c = &agent.context;
                eprintln!(
                    "messages: {} · context: {} tokens (est. {}) · total in/out: {}/{}",
                    c.len(),
                    c.last_input_tokens,
                    c.estimate_tokens(),
                    c.total.input_tokens,
                    c.total.output_tokens
                );
            }
            prompt => {
                if let Err(e) = agent.run(prompt) {
                    eprintln!("error: {e:#}");
                }
            }
        }
    }
    Ok(())
}
