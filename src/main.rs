mod agent;
mod context;
mod mcp;
mod message;
mod provider;
mod tools;

use std::io::{self, BufRead, Write};

use anyhow::{anyhow, bail, Result};

use agent::{Agent, AgentConfig};
use provider::{anthropic::Anthropic, ollama, openai::OpenAiCompat, Provider};
use tools::{Registry, ToolCtx};

const USAGE: &str = "\
harness — a small model-agnostic agent

USAGE:
    harness [OPTIONS] [PROMPT...]

    With a PROMPT, runs it once and exits. Without one, starts a REPL.

OPTIONS:
    -p, --provider <NAME>   anthropic (default, official Rust SDK) | ollama
                            (local models) | openai (any OpenAI-compatible
                            server) [env HARNESS_PROVIDER]
    -m, --model <ID>        Model id [env HARNESS_MODEL; anthropic default
                            claude-opus-5-6, otherwise required]
        --base-url <URL>    API base URL for the openai or ollama
                            provider [env HARNESS_BASE_URL]; ollama
                            defaults to OLLAMA_HOST or localhost:11434
        --effort <LEVEL>    Effort: low|medium|high|xhigh|max (Anthropic), sent
                            as reasoning_effort to OpenAI-compatible servers
        --max-turns <N>     Max model calls per prompt [default 50]
        --max-tokens <N>    Max output tokens per call [default 16000]
    -y, --yes               Run bash/write/edit without asking
        --metrics <PATH>    With a PROMPT: write run stats + answer as JSON
        --mcp <TARGET>      Load tools from an MCP server: an http(s) URL
                            (streamable HTTP) or a command to run over stdio
                            (repeatable)
        --tools <NAMES>     Comma-separated built-in tools to offer (default
                            all: read,write,edit,list,bash,grep,glob); MCP
                            tools are always added
    -h, --help              Show this help

REPL COMMANDS:
    /provider [NAME]   switch provider (anthropic or ollama), then pick a model
    /model [NAME]      switch model: lists the current provider's models
    /clear             reset the conversation
    /usage             show token usage
    /exit              quit
";

struct Args {
    provider: Option<String>,
    model: Option<String>,
    base_url: Option<String>,
    effort: Option<String>,
    max_turns: usize,
    max_tokens: u32,
    yes: bool,
    metrics: Option<String>,
    mcp: Vec<String>,
    tools: Option<Vec<String>>,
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
        metrics: None,
        mcp: Vec::new(),
        tools: None,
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
            "--metrics" => a.metrics = Some(val()?),
            "--mcp" => a.mcp.push(val()?),
            "--tools" => {
                a.tools = Some(val()?.split(',').map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect())
            }
            s if s.starts_with('-') && rest.is_empty() => bail!("unknown option {s}\n\n{USAGE}"),
            _ => rest.push(arg),
        }
    }
    if !rest.is_empty() {
        a.prompt = Some(rest.join(" "));
    }
    Ok(a)
}

const DEFAULT_ANTHROPIC_MODEL: &str = "claude-opus-5-6";

fn build_provider(name: &str, model: Option<String>, a: &Args) -> Result<Box<dyn Provider>> {
    Ok(match name {
        "anthropic" => Box::new(Anthropic::new(
            model.unwrap_or_else(|| DEFAULT_ANTHROPIC_MODEL.into()),
            a.effort.clone(),
        )?),
        "ollama" => {
            let root = ollama_root(a);
            let model = match model {
                Some(m) => m,
                None => bail!(
                    "--model (or HARNESS_MODEL) is required for the ollama provider; installed: {}",
                    ollama::list_models(&root)?.join(", ")
                ),
            };
            // No API key: never send another service's key to this server.
            Box::new(OpenAiCompat::new("ollama", model, Some(format!("{root}/v1")), None, a.effort.clone()))
        }
        "openai" => {
            let model =
                model.ok_or_else(|| anyhow!("--model (or HARNESS_MODEL) is required for the openai provider"))?;
            // HARNESS_API_KEY lets you use a different key for a non-OpenAI server.
            let key = std::env::var("HARNESS_API_KEY")
                .or_else(|_| std::env::var("OPENAI_API_KEY"))
                .ok()
                .map(|k| k.trim().to_string())
                .filter(|k| !k.is_empty());
            Box::new(OpenAiCompat::new("openai", model, a.base_url.clone(), key, a.effort.clone()))
        }
        other => bail!("unknown provider `{other}` (expected anthropic, ollama or openai)"),
    })
}

/// --base-url belongs to the provider chosen at startup, so it only applies
/// here if that was ollama.
fn ollama_root(a: &Args) -> String {
    let explicit = a.base_url.clone().filter(|_| a.provider.as_deref() == Some("ollama"));
    ollama::root(explicit.or_else(|| std::env::var("OLLAMA_HOST").ok()).as_deref())
}

/// Show a numbered list and read a choice: a number or a name. None = cancelled.
fn choose(what: &str, options: &[String], current: &str) -> Result<Option<String>> {
    for (i, o) in options.iter().enumerate() {
        eprintln!("  {}. {o}{}", i + 1, if o == current { "  (current)" } else { "" });
    }
    eprint!("{what} (number or name, Enter to cancel): ");
    io::stderr().flush()?;
    let mut line = String::new();
    io::stdin().lock().read_line(&mut line)?;
    let line = line.trim();
    if line.is_empty() {
        return Ok(None);
    }
    match line.parse::<usize>() {
        Ok(n) => match n.checked_sub(1).and_then(|i| options.get(i)) {
            Some(o) => Ok(Some(o.clone())),
            None => bail!("no option {n}"),
        },
        Err(_) => Ok(Some(line.to_string())),
    }
}

/// `/provider [name]`: pick a provider, then one of its models.
fn switch_provider(agent: &mut Agent, arg: &str, args: &Args) -> Result<()> {
    let options = ["anthropic".to_string(), "ollama".to_string()];
    let name = if arg.is_empty() {
        match choose("provider", &options, agent.provider().name())? {
            Some(n) => n,
            None => return Ok(()),
        }
    } else {
        arg.to_string()
    };
    if !options.contains(&name) {
        bail!("unknown provider `{name}` (expected anthropic or ollama)");
    }
    switch_model(agent, &name, "", args)
}

/// `/model [name]`: pick one of `provider`'s models and switch to it. Nothing
/// changes unless a valid model is chosen.
fn switch_model(agent: &mut Agent, provider: &str, arg: &str, args: &Args) -> Result<()> {
    let current = if agent.provider().name() == provider { agent.provider().model().to_string() } else { String::new() };
    let pick = |models: &[String]| {
        if arg.is_empty() { choose("model", models, &current) } else { Ok(Some(arg.to_string())) }
    };
    let model = match provider {
        "anthropic" => {
            let api = Anthropic::new(DEFAULT_ANTHROPIC_MODEL.into(), None)?;
            let models = api.list_models()?;
            match pick(&models)? {
                Some(m) if models.contains(&m) => Some(m),
                Some(m) => Some(api.resolve_model(&m)?),
                None => None,
            }
        }
        "ollama" => {
            let models = ollama::list_models(&ollama_root(args))?;
            if models.is_empty() {
                bail!("no chat models installed in Ollama (get one with `ollama pull <model>`)");
            }
            match pick(&models)? {
                Some(m) => {
                    let latest = format!("{m}:latest");
                    let found = models.iter().find(|x| **x == m || **x == latest).cloned();
                    Some(found.ok_or_else(|| {
                        anyhow!("`{m}` is not an installed Ollama chat model (installed: {})", models.join(", "))
                    })?)
                }
                None => None,
            }
        }
        _ if arg.is_empty() => {
            bail!("can't list models for the {provider} provider; use /model <name>, or /provider to switch")
        }
        _ => Some(arg.to_string()),
    };
    let Some(model) = model else { return Ok(()) };
    if model != current {
        agent.set_provider(build_provider(provider, Some(model), args)?);
    }
    eprintln!("(using {} · {})", agent.provider().name(), agent.provider().model());
    Ok(())
}

fn system_prompt(cwd: &str) -> String {
    format!(
        "You are a capable software agent working on the user's machine.\n\
         Use the tools you are given to explore the working directory. \
         Use them to investigate before answering, and to make the changes the user asks for. \
         Read a file before overwriting it. Keep answers concise.\n\n\
         Working directory: {cwd}\n\
         Platform: {}",
        std::env::consts::OS
    )
}

fn main() -> Result<()> {
    let cwd = std::env::current_dir()?;
    let args = parse_args()?;

    let provider = build_provider(args.provider.as_deref().unwrap_or("anthropic"), args.model.clone(), &args)?;
    let mut system = system_prompt(&cwd.display().to_string());
    let mut registry = Registry::default_tools();
    if let Some(names) = &args.tools {
        registry.retain(names)?;
    }
    let mut mcp_connect_ms = 0.0;
    for cmd in &args.mcp {
        let t = std::time::Instant::now();
        let (instructions, tools) = mcp::Client::connect(cmd)?.into_tools()?;
        mcp_connect_ms += t.elapsed().as_secs_f64() * 1e3;
        let names: Vec<String> = tools.iter().map(|t| t.spec().name).collect();
        eprintln!("mcp: `{cmd}` → {}", names.join(", "));
        tools.into_iter().for_each(|t| registry.push(t));
        if let Some(i) = instructions {
            system.push_str("\n\n");
            system.push_str(&i);
        }
    }

    let config = AgentConfig {
        system,
        max_turns: args.max_turns,
        max_tokens: args.max_tokens,
        auto_approve: args.yes,
    };
    let mut agent = Agent::new(provider, registry, ToolCtx { cwd }, config);

    if let Some(prompt) = &args.prompt {
        let start = std::time::Instant::now();
        let result = agent.run(prompt);
        if let Some(path) = &args.metrics {
            let (answer, error) = match &result {
                Ok(t) => (t.clone(), None),
                Err(e) => (String::new(), Some(format!("{e:#}"))),
            };
            let report = serde_json::json!({
                "model": agent.provider().model(),
                "elapsed_secs": start.elapsed().as_secs_f64(),
                "mcp_connect_ms": mcp_connect_ms,
                "stats": agent.stats,
                "answer": answer,
                "error": error,
            });
            std::fs::write(path, serde_json::to_string_pretty(&report)?)?;
        }
        result?;
        return Ok(());
    }

    eprintln!(
        "harness · {} · {} — /provider, /model to switch, /exit to quit",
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
        let (cmd, arg) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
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
            _ if cmd == "/provider" || cmd == "/model" => {
                let result = if cmd == "/provider" {
                    switch_provider(&mut agent, arg.trim(), &args)
                } else {
                    let current = agent.provider().name().to_string();
                    switch_model(&mut agent, &current, arg.trim(), &args)
                };
                if let Err(e) = result {
                    eprintln!("error: {e:#}");
                }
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
