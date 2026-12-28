//! Conversation state. Deliberately minimal for now: this is where trimming,
//! summarisation/compaction and persistence will go.

use std::collections::HashMap;

use serde_json::json;

use crate::message::{Block, Message};
use crate::provider::Usage;

#[derive(Default)]
pub struct Context {
    messages: Vec<Message>,
    /// Input tokens the provider reported on the most recent request — the best
    /// measure of how full the context window currently is.
    pub last_input_tokens: u64,
    pub total: Usage,
}

impl Context {
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    pub fn push(&mut self, m: Message) {
        self.messages.push(m);
    }

    pub fn len(&self) -> usize {
        self.messages.len()
    }

    /// Roll back to an earlier length (e.g. after a failed request).
    pub fn truncate(&mut self, len: usize) {
        self.messages.truncate(len);
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// Make the history acceptable to a different provider or model: drop
    /// blocks only their producer understands, give tool calls ids that are
    /// unique across the conversation (Anthropic requires it; ids recovered
    /// from local models' text repeat), and make every tool input an object.
    pub fn make_portable(&mut self) {
        let mut next = 0;
        let mut ids: HashMap<String, String> = HashMap::new();
        for m in &mut self.messages {
            m.content.retain(|b| !matches!(b, Block::Opaque { .. }));
            // Results answer the calls in the message just before them.
            if m.content.iter().any(|b| matches!(b, Block::ToolCall { .. })) {
                ids.clear();
            }
            for b in &mut m.content {
                match b {
                    Block::ToolCall { id, input, .. } => {
                        let new = format!("prior_call_{next}");
                        next += 1;
                        ids.insert(std::mem::replace(id, new.clone()), new);
                        if !input.is_object() {
                            *input = json!({ "invalid_input": input.take() });
                        }
                    }
                    Block::ToolResult { id, .. } => {
                        if let Some(new) = ids.get(id) {
                            *id = new.clone();
                        }
                    }
                    _ => {}
                }
            }
            if m.content.is_empty() {
                m.content.push(Block::Text { text: "(no visible reply)".into() });
            }
        }
    }

    pub fn record_usage(&mut self, u: Usage) {
        self.last_input_tokens = u.input_tokens;
        self.total.input_tokens += u.input_tokens;
        self.total.output_tokens += u.output_tokens;
    }

    /// Rough size estimate (~4 chars/token) for when no provider count exists yet.
    pub fn estimate_tokens(&self) -> usize {
        serde_json::to_string(&self.messages).map_or(0, |s| s.len() / 4)
    }

    /// Hook called before every model request. Context management (dropping
    /// old tool output, compaction, etc.) plugs in here.
    pub fn prepare(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::Role;

    #[test]
    fn portable_history_has_unique_paired_ids_and_no_opaque_blocks() {
        let mut c = Context::default();
        for input in [json!({"path": "a"}), json!("not an object")] {
            c.push(Message {
                role: Role::Assistant,
                content: vec![
                    Block::Opaque { provider: "anthropic".into(), raw: json!({"type": "thinking"}) },
                    Block::ToolCall { id: "text_call_0".into(), name: "read".into(), input },
                ],
            });
            c.push(Message {
                role: Role::User,
                content: vec![Block::ToolResult { id: "text_call_0".into(), content: "x".into(), is_error: false }],
            });
        }
        c.push(Message {
            role: Role::Assistant,
            content: vec![Block::Opaque { provider: "anthropic".into(), raw: json!({}) }],
        });
        c.make_portable();

        let mut seen = Vec::new();
        for pair in c.messages()[..4].chunks(2) {
            let [Block::ToolCall { id, input, .. }] = &pair[0].content[..] else { panic!("{pair:?}") };
            let [Block::ToolResult { id: result_id, .. }] = &pair[1].content[..] else { panic!("{pair:?}") };
            assert_eq!(id, result_id);
            assert!(input.is_object());
            seen.push(id.clone());
        }
        assert_ne!(seen[0], seen[1]);
        assert!(!c.messages()[4].text().is_empty());
    }
}
