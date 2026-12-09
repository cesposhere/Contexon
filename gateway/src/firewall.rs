//! firewall.rs -- The Security Guard (Edge Firewall)
//!
//! What it does: Runs two checks on every incoming message before caching or AI:
//! - Aho-Corasick scanner (high-speed multi-pattern DFA): Blocks jailbreak and
//!   prompt-injection attempts like "ignore previous instructions" with HTTP 403.
//! - Regex redactor: Replaces emails, credit card numbers, and API secrets with
//!   `[REDACTED_EMAIL]`, `[REDACTED_CARD]`, and `[REDACTED_SECRET]`.
//!
//! Why it matters: Stops prompt-injection attacks at the front door and ensures
//! private user data is never cached or forwarded to external AI providers.

use std::sync::atomic::{AtomicU64, Ordering};

use aho_corasick::AhoCorasick;
use regex::Regex;
use thiserror::Error;

use crate::config::FirewallConfig;

/// Errors raised when compiling firewall rules or blocking malicious input.
#[derive(Debug, Error)]
pub enum FirewallError {
    #[error("prompt injection detected")]
    PromptInjection,
    #[error("firewall init error: {0}")]
    Init(String),
}

/// Stateless, thread-safe edge inspector with atomic Prometheus counters.
pub struct EdgeFirewall {
    enabled: bool,
    ac: AhoCorasick,
    email_re: Regex,
    card_re: Regex,
    secret_re: Regex,
    blocked_count: AtomicU64,
    redacted_count: AtomicU64,
}

impl EdgeFirewall {
    /// Compiles the Aho-Corasick DFA and PII/secret regular expressions at startup.
    pub fn new(cfg: &FirewallConfig) -> Result<Self, FirewallError> {
        // Build a single case-insensitive automaton over all block patterns so scanning
        // stays O(input_len) regardless of how many signatures are configured.
        let ac = AhoCorasick::builder()
            .ascii_case_insensitive(true)
            .build(&cfg.block_patterns)
            .map_err(|e| FirewallError::Init(e.to_string()))?;

        // Compile PII and API secret patterns once at startup rather than per request.
        let email_re = Regex::new(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
            .map_err(|e| FirewallError::Init(e.to_string()))?;
        let card_re = Regex::new(r"\b(?:\d[ -]*?){13,16}\b")
            .map_err(|e| FirewallError::Init(e.to_string()))?;
        let secret_re = Regex::new(r"\b(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{30,})\b")
            .map_err(|e| FirewallError::Init(e.to_string()))?;

        Ok(Self {
            enabled: cfg.enabled,
            ac,
            email_re,
            card_re,
            secret_re,
            blocked_count: AtomicU64::new(0),
            redacted_count: AtomicU64::new(0),
        })
    }

    /// Inspects `text`, rejecting prompt injections or returning `(sanitized_text, pii_redacted)`.
    pub fn inspect(&self, text: &str) -> Result<(String, bool), FirewallError> {
        // Short-circuit immediately when the firewall is disabled in config.yaml.
        if !self.enabled {
            return Ok((text.to_string(), false));
        }

        // Check blocklist signatures first so malicious prompts never reach cache or ONNX.
        if self.ac.is_match(text) {
            self.blocked_count.fetch_add(1, Ordering::Relaxed);
            return Err(FirewallError::PromptInjection);
        }

        // Sequentially mask emails, provider API secrets, and 13-16 digit card numbers.
        // `replace_all` returns a `Cow<str>` so untouched segments avoid allocations.
        let after_email = self.email_re.replace_all(text, "[REDACTED_EMAIL]");
        let after_secret = self
            .secret_re
            .replace_all(&after_email, "[REDACTED_SECRET]");
        let sanitized = self
            .card_re
            .replace_all(&after_secret, "[REDACTED_CARD]")
            .into_owned();

        // Flag `pii_redacted = true` whenever any substitution altered the original text.
        if sanitized != text {
            self.redacted_count.fetch_add(1, Ordering::Relaxed);
            Ok((sanitized, true))
        } else {
            Ok((sanitized, false))
        }
    }

    /// Returns total requests rejected due to prompt-injection matches.
    pub fn blocked_count(&self) -> u64 {
        self.blocked_count.load(Ordering::Relaxed)
    }

    /// Returns total requests where PII or secrets were masked.
    pub fn redacted_count(&self) -> u64 {
        self.redacted_count.load(Ordering::Relaxed)
    }
}
