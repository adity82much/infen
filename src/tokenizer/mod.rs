//! Qwen3-compatible byte-level BPE, chat formatting, and streaming decode.

mod bpe;
mod chat;
mod decode;

use std::path::Path;

use crate::{Error, Result};

pub use bpe::{AddedToken, SpecialTokenPolicy};
pub use chat::{
    ChatContent, ChatMessage, ChatTemplateError, ChatTemplateOptions, render_qwen3_chat,
};
pub use decode::{DecodeError, IncrementalDecoder, InvalidUtf8Policy};

/// A vocabulary token identifier.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct TokenId(u32);

impl TokenId {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

impl From<u32> for TokenId {
    fn from(value: u32) -> Self {
        Self(value)
    }
}

impl From<TokenId> for u32 {
    fn from(value: TokenId) -> Self {
        value.0
    }
}

/// An immutable tokenizer built from the pinned Qwen3 assets.
#[derive(Debug)]
pub struct Tokenizer {
    bpe: bpe::ByteLevelBpe,
}

impl Tokenizer {
    /// Load `vocab.json`, `merges.txt`, and `tokenizer.json` from a model directory.
    pub fn load(directory: impl AsRef<Path>) -> Result<Self> {
        bpe::ByteLevelBpe::load(directory)
            .map(|bpe| Self { bpe })
            .map_err(map_bpe_error)
    }

    /// Encode text with an explicit policy for strings marked as special tokens.
    pub fn encode(&self, text: &str, policy: SpecialTokenPolicy) -> Result<Vec<TokenId>> {
        self.bpe
            .encode(text, policy)
            .map(|ids| ids.into_iter().map(TokenId).collect())
            .map_err(map_bpe_error)
    }

    /// Decode token IDs, optionally omitting tokens marked special by the assets.
    pub fn decode(&self, ids: &[TokenId], skip_special: bool) -> Result<String> {
        let raw: Vec<u32> = ids.iter().map(|id| id.0).collect();
        self.bpe.decode(&raw, skip_special).map_err(map_bpe_error)
    }

    /// Decode token IDs to their original byte stream.
    pub fn decode_bytes(&self, ids: &[TokenId], skip_special: bool) -> Result<Vec<u8>> {
        let raw: Vec<u32> = ids.iter().map(|id| id.0).collect();
        self.bpe
            .decode_bytes(&raw, skip_special)
            .map_err(map_bpe_error)
    }

    pub fn token_id(&self, token: &str) -> Option<TokenId> {
        self.bpe.token_id(token).map(TokenId)
    }

    pub fn special_token_id(&self, token: &str) -> Option<TokenId> {
        self.bpe.special_token_id(token).map(TokenId)
    }

    pub fn is_special(&self, id: TokenId) -> bool {
        self.bpe.is_special(id.0)
    }

    pub fn token(&self, id: TokenId) -> Option<&str> {
        self.bpe.token(id.0)
    }

    pub fn vocab_len(&self) -> usize {
        self.bpe.vocab_len()
    }

    pub fn base_vocab_len(&self) -> usize {
        self.bpe.base_vocab_len()
    }

    pub fn added_tokens(&self) -> &[AddedToken] {
        self.bpe.added_tokens()
    }
}

fn map_bpe_error(error: bpe::BpeError) -> Error {
    match error {
        bpe::BpeError::Io { context, source } => Error::Io { context, source },
        other => Error::InvalidToken(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::TokenId;

    #[test]
    fn token_id_round_trips_u32() {
        let token = TokenId::new(151_645);
        assert_eq!(token.get(), 151_645);
        assert_eq!(u32::from(token), 151_645);
    }
}
