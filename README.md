# harness

I am experimenting making my own custom harness in rust. Specifically for running small models from Ollama, but also supports Antrhopic and OpenAI API.

## Run

```bash
# Local model through Ollama
cargo run -- -p ollama -m qwen2.5-coder-32k:latest

# Claude (default: claude-opus-5-6)
cargo run

# One prompt, then exit
cargo run -- -p ollama -m qwen2.5-coder-32k:latest "What does this project do?"
```

To use it from any folder, install it (and again after changing the code):

```bash
cargo install --path .
harness -p ollama -m qwen2.5-coder-32k:latest
```

Claude needs `ant auth login` or `ANTHROPIC_API_KEY`. Ollama needs to be running,
at `OLLAMA_HOST` or `localhost:11434`. Run `harness --help` for all options.

## Commands

| Command | What it does |
|---|---|
| `/provider [name]` | Switch between `anthropic` and `ollama`, then pick a model |
| `/model [name]` | Switch model; with no name, lists the ones available |
| `/clear` | Reset the conversation |
| `/usage` | Show token usage |
| `/exit` | Quit |

Switching provider or model keeps the conversation.

## Tools

| Tool | What it does | Asks first |
|---|---|---|
| `read` | Read a text file | No |
| `write` | Create or replace a file | Yes |
| `edit` | Replace exact text in a file | Yes |
| `list` | Show a directory tree | No |
| `bash` | Run a shell command | Yes |
| `grep` | Search file contents by regex | No |
| `glob` | Find files by path pattern | No |

- `--yes` skips the approval prompts.
- `--tools read,grep` offers only the named built-in tools.
- `--mcp <url or command>` adds tools from an MCP server. These run without asking.

Tools start in the current folder but are not sandboxed to it.

## Code

| Path | Purpose |
|---|---|
| `src/main.rs` | Options, REPL and commands |
| `src/agent.rs` | The agent loop and approval prompts |
| `src/context.rs` | Conversation history |
| `src/message.rs` | Provider-neutral message types |
| `src/provider/` | Anthropic, Ollama and OpenAI-compatible backends |
| `src/tools/` | Built-in tools |
| `src/mcp.rs` | MCP client |

Run the tests with `cargo test`.
