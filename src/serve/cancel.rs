//! Annulation coopérative des jobs internes du moteur.
//!
//! Une session (WebSocket realtime) numérote ses tours. Annuler le tour
//! courant incrémente le numéro : chaque job pris avec l'ancien numéro devient
//! périmé. Le moteur ignore un job périmé dès sa prise, et le sink LLM ou le
//! callback audio d'un job déjà lancé rendent une erreur au prochain appel,
//! qui coupe le decode ou la synthèse au lot suivant.

// NOTE: seul `/v1/realtime` (ws, stt, tts) crée des jobs internes.
#![cfg_attr(
    not(all(feature = "ws", feature = "stt", feature = "tts")),
    allow(dead_code)
)]

use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use super::error::{ServeError, ServeResult};

/// Compteur de tours d'une session, partagé avec ses jobs.
#[derive(Clone, Default)]
pub(super) struct Turns {
    closed: Arc<AtomicBool>,
    current: Arc<AtomicU64>,
}

impl Turns {
    /// Jeton du tour courant : périmé dès [`Self::cancel`] ou [`Self::close`].
    pub(super) fn token(&self) -> TurnToken {
        TurnToken {
            turns: self.clone(),
            id: Some(self.current.load(Ordering::Acquire)),
        }
    }

    /// Jeton de session : périmé seulement à la fermeture (transcription d'un
    /// tour utilisateur, qui survit à une interruption de la réponse).
    pub(super) fn session_token(&self) -> TurnToken {
        TurnToken {
            turns: self.clone(),
            id: None,
        }
    }

    /// Périme les jetons du tour courant.
    pub(super) fn cancel(&self) {
        self.current.fetch_add(1, Ordering::AcqRel);
    }

    /// Périme tous les jetons, présents et futurs.
    pub(super) fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.cancel();
    }
}

/// Jeton porté par un job interne.
#[derive(Clone)]
pub(super) struct TurnToken {
    turns: Turns,
    id: Option<u64>,
}

impl TurnToken {
    /// Vrai si la session est fermée ou si le tour a été annulé.
    pub(super) fn is_stale(&self) -> bool {
        self.turns.closed.load(Ordering::Acquire)
            || self
                .id
                .is_some_and(|id| id != self.turns.current.load(Ordering::Acquire))
    }

    /// Erreur d'annulation si le jeton est périmé, pour un sink LLM.
    pub(super) fn check(&self) -> ServeResult<()> {
        if self.is_stale() {
            return Err(ServeError::io("tour annulé", interrupted()));
        }
        Ok(())
    }

    /// Même contrôle pour un callback audio du crate.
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
    io::Error::new(io::ErrorKind::Interrupted, "tour annulé")
}

#[cfg(test)]
mod tests {
    use super::*;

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
