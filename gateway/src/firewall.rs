use std::sync::atomic::{AtomicU64, Ordering};

use aho_corasick::AhoCorasick;
use regex::Regex;
use thiserror::Error;

use crate::config::FirewallConfig;

#[derive(Debug, Error)]
pub enum FirewallError {
    #[error("prompt injection detected")]
    PromptInjection,
    #[error("firewall init error: {0}")]
    Init(String),
}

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
    pub fn new(cfg: &FirewallConfig) -> Result<Self, FirewallError> {
        let ac = AhoCorasick::builder()
            .ascii_case_insensitive(true)
            .build(&cfg.block_patterns)
            .map_err(|e| FirewallError::Init(e.to_string()))?;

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

    pub fn inspect(&self, text: &str) -> Result<(String, bool), FirewallError> {
        if !self.enabled {
            return Ok((text.to_string(), false));
        }

        if self.ac.is_match(text) {
            self.blocked_count.fetch_add(1, Ordering::Relaxed);
            return Err(FirewallError::PromptInjection);
        }

        let after_email = self.email_re.replace_all(text, "[REDACTED_EMAIL]");
        let after_secret = self
            .secret_re
            .replace_all(&after_email, "[REDACTED_SECRET]");
        let sanitized = self
            .card_re
            .replace_all(&after_secret, "[REDACTED_CARD]")
            .into_owned();

        if sanitized != text {
            self.redacted_count.fetch_add(1, Ordering::Relaxed);
            Ok((sanitized, true))
        } else {
            Ok((sanitized, false))
        }
    }

    pub fn blocked_count(&self) -> u64 {
        self.blocked_count.load(Ordering::Relaxed)
    }

    pub fn redacted_count(&self) -> u64 {
        self.redacted_count.load(Ordering::Relaxed)
    }
}
