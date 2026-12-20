//! User notifications. Each distinct message is shown at most once until `reset()`
//! (e.g. a config reload), preventing spam when multiple broken covers alternate
//! across capture cycles.

use std::collections::{HashSet, VecDeque};

const MAX_QUEUE: usize = 16;
const MAX_SEEN: usize = 64;
const MAX_MSG_BYTES: usize = 768;

#[derive(Debug, Default)]
pub struct Notifier {
    seen: HashSet<String>,
    seen_order: VecDeque<String>,
    queue: VecDeque<String>,
}

fn sanitize_msg(raw: String) -> String {
    let mut cleaned = if raw.contains(['\n', '\r', '\t']) {
        raw.chars()
            .map(|c| match c {
                '\n' | '\r' | '\t' => ' ',
                _ => c,
            })
            .collect()
    } else {
        raw
    };
    if cleaned.len() > MAX_MSG_BYTES {
        let mut cut = MAX_MSG_BYTES.saturating_sub(3);
        while cut > 0 && !cleaned.is_char_boundary(cut) {
            cut -= 1;
        }
        cleaned.truncate(cut);
        cleaned.push_str("...");
    }
    cleaned
}

impl Notifier {
    pub fn push(&mut self, msg: impl Into<String>) {
        let msg = sanitize_msg(msg.into());
        if self.seen.contains(&msg) {
            return;
        }
        if self.seen.len() >= MAX_SEEN
            && let Some(oldest) = self.seen_order.pop_front()
        {
            self.seen.remove(&oldest);
        }
        self.seen.insert(msg.clone());
        self.seen_order.push_back(msg.clone());
        // keep the queue bounded in case the shim stops draining it
        if self.queue.len() >= MAX_QUEUE {
            self.queue.pop_front();
        }
        self.queue.push_back(msg);
    }

    /// After a config change, previous errors may be shown again.
    pub fn reset(&mut self) {
        self.seen.clear();
        self.seen_order.clear();
    }

    pub fn pop(&mut self) -> Option<String> {
        self.queue.pop_front()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedups_consecutive_and_alternating() {
        let mut n = Notifier::default();
        n.push("a");
        n.push("a");
        n.push("b");
        n.push("a");
        n.push("b");
        assert_eq!(n.pop().as_deref(), Some("a"));
        assert_eq!(n.pop().as_deref(), Some("b"));
        assert_eq!(n.pop(), None);
    }

    #[test]
    fn reset_allows_repeat() {
        let mut n = Notifier::default();
        n.push("a");
        n.reset();
        n.push("a");
        assert_eq!(n.pop().as_deref(), Some("a"));
        assert_eq!(n.pop().as_deref(), Some("a"));
    }

    #[test]
    fn queue_is_bounded() {
        let mut n = Notifier::default();
        for i in 0..100 {
            n.push(i.to_string());
        }
        assert_eq!(std::iter::from_fn(|| n.pop()).count(), MAX_QUEUE);
    }

    #[test]
    fn long_utf8_message_truncates_cleanly() {
        let mut n = Notifier::default();
        let msg = "я".repeat(500);
        n.push(msg);
        let out = n.pop().expect("truncated message");
        assert!(out.len() <= MAX_MSG_BYTES);
        assert!(out.ends_with("..."));
    }
}
