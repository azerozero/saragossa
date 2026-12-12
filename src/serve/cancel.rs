//! Cooperative cancellation of the engine's internal jobs.
//!
//! A session (realtime WebSocket) numbers its turns. Cancelling the current
//! turn increments the number: every job taken with the old number becomes
//! stale. The engine skips a stale job as soon as it picks it up, and the LLM
//! sink or audio callback of a job already running returns an error on the
//! next call, which stops decode or synthesis at the next batch.

// NOTE: only `/v1/realtime` (ws, stt, tts) creates internal jobs.
#![cfg_attr(
    not(all(feature = "ws", feature = "stt", feature = "tts")),
    allow(dead_code)
)]

use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use super::error::{ServeError, ServeResult};

/// Turn counter of a session, shared with its jobs.
#[derive(Clone, Default)]
pub(super) struct Turns {
    closed: Arc<AtomicBool>,
    current: Arc<AtomicU64>,
}

impl Turns {
    /// Token of the current turn: stale as soon as [`Self::cancel`] ou [`Self::close`].
    pub(super) fn token(&self) -> TurnToken {
        TurnToken {
            turns: self.clone(),
            id: Some(self.current.load(Ordering::Acquire)),
        }
    }

    /// Session token: stale only on close (transcription of a user turn, which
    /// survives an interruption of the reply).
    pub(super) fn session_token(&self) -> TurnToken {
        TurnToken {
            turns: self.clone(),
            id: None,
        }
    }

    /// Makes the tokens of the current turn stale.
    pub(super) fn cancel(&self) {
        self.current.fetch_add(1, Ordering::AcqRel);
    }

    /// Makes all tokens stale, present and future.
    pub(super) fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.cancel();
    }
}

/// Token carried by an internal job.
#[derive(Clone)]
pub(super) struct TurnToken {
    turns: Turns,
    id: Option<u64>,
}

impl TurnToken {
    /// True if the session is closed or the turn was cancelled.
    pub(super) fn is_stale(&self) -> bool {
        self.turns.closed.load(Ordering::Acquire)
            || self
                .id
                .is_some_and(|id| id != self.turns.current.load(Ordering::Acquire))
    }

    /// Cancellation error if the token is stale, for an LLM sink.
    pub(super) fn check(&self) -> ServeResult<()> {
        if self.is_stale() {
            return Err(ServeError::io("turn cancelled", interrupted()));
        }
        Ok(())
    }

    /// Same check for an audio callback of the crate.
    #[cfg(feature = "tts")]
    pub(super) fn check_infer(&self) -> saragossa::Result<()> {
        if self.is_stale() {
            return Err(saragossa::InferError::Io {
                path: std::path::PathBuf::from("/v1/realtime"),
                source: interrupted(),
            });
        }
        Ok(())
    }
}

fn interrupted() -> io::Error {
    io::Error::new(io::ErrorKind::Interrupted, "turn cancelled")
}

#[cfg(test)]
mod tests {
    use super::super::duty::{assert_pays_debt, assert_wakes, watch, TEST_LOCK};
    use super::*;
    use saragossa::runtime_flags::{duty_request_interrupted, duty_sleep_with, duty_wake_epoch};

    #[test]
    fn cancel_interrupts_its_own_sleep_within_one_slice() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        let turns = Turns::default();
        let token = turns.token();
        let _duty = watch(move || token.is_stale());
        let epoch = duty_wake_epoch();
        assert_wakes(|| turns.cancel(), duty_request_interrupted);
        assert_eq!(duty_wake_epoch(), epoch);
    }

    #[test]
    fn session_disconnect_interrupts_its_own_sleep_within_one_slice() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        let turns = Turns::default();
        let token = turns.session_token();
        let _duty = watch(move || token.is_stale());
        let epoch = duty_wake_epoch();
        assert_wakes(|| turns.close(), duty_request_interrupted);
        assert_eq!(duty_wake_epoch(), epoch);
    }

    #[test]
    fn unrelated_cancel_or_close_does_not_forgive_duty_debt() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        for finish in [Turns::cancel, Turns::close] {
            let session_a = Turns::default();
            let token_a = session_a.token();
            let session_b = Turns::default();
            let token_b = session_b.token();
            let _duty = watch(move || token_b.is_stale());
            assert_pays_debt(|| finish(&session_a));
            assert!(token_a.is_stale());
            assert!(!duty_request_interrupted());
        }
    }

    #[test]
    fn cancellation_during_command_buffer_interrupts_the_following_sleep() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        let turns = Turns::default();
        let token = turns.token();
        let _duty = watch(move || token.is_stale());
        turns.cancel();
        assert!(duty_sleep_with(
            12_000_000_000,
            |_| unreachable!("cancelled before sleep"),
            duty_request_interrupted,
        ));
    }

    #[test]
    fn cancel_stales_turn_tokens_but_not_session_tokens() {
        let turns = Turns::default();
        let turn = turns.token();
        let session = turns.session_token();
        assert!(!turn.is_stale() && turn.check().is_ok());
        turns.cancel();
        assert!(turn.is_stale() && turn.check().is_err());
        assert!(!session.is_stale());
        assert!(!turns.token().is_stale());
        turns.close();
        assert!(session.is_stale() && turns.token().is_stale());
    }
}
