//! Conversation state. Deliberately minimal for now: this is where trimming,
//! summarisation/compaction and persistence will go.

use crate::message::Message;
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
