//! Incremental UTF-8 decoding for token byte fragments.
//!
//! A tokenizer token is a byte fragment, not necessarily a complete UTF-8
//! string.  This decoder therefore retains only a trailing, incomplete scalar
//! between calls.  The pinned Qwen tokenizer uses the `replace` decode policy,
//! represented by [`InvalidUtf8Policy::Replace`].

use std::error::Error;
use std::fmt;

/// What to do when token bytes do not form valid UTF-8.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum InvalidUtf8Policy {
    /// Match the pinned tokenizer's `errors = "replace"` setting.
    #[default]
    Replace,
    /// Return a typed error and leave the decoder state unchanged.
    Strict,
}

/// A malformed byte stream reported by a strict [`IncrementalDecoder`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DecodeError {
    /// An invalid sequence occurred (as opposed to a merely incomplete scalar).
    InvalidSequence {
        /// Byte offset in `pending_bytes + bytes` passed to the failed call.
        valid_up_to: usize,
        /// Number of bytes known to belong to the invalid sequence.
        error_len: usize,
    },
    /// [`IncrementalDecoder::finish`] found a truncated scalar.
    IncompleteSequence { bytes: Vec<u8> },
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSequence {
                valid_up_to,
                error_len,
            } => write!(
                f,
                "invalid UTF-8 sequence at byte {valid_up_to} (length {error_len})"
            ),
            Self::IncompleteSequence { bytes } => write!(
                f,
                "incomplete UTF-8 sequence at end of stream ({} byte(s))",
                bytes.len()
            ),
        }
    }
}

impl Error for DecodeError {}

/// Converts token byte fragments into valid, complete text incrementally.
#[derive(Clone, Debug, Default)]
pub struct IncrementalDecoder {
    policy: InvalidUtf8Policy,
    // A valid prefix of one UTF-8 scalar. It can contain at most three bytes.
    pending: Vec<u8>,
}

impl IncrementalDecoder {
    /// Creates a decoder with the pinned tokenizer's replacement policy.
    pub fn new() -> Self {
        Self::with_policy(InvalidUtf8Policy::Replace)
    }

    /// Creates a decoder with an explicit invalid-byte policy.
    pub fn with_policy(policy: InvalidUtf8Policy) -> Self {
        Self {
            policy,
            pending: Vec::with_capacity(3),
        }
    }

    /// Returns the configured invalid-byte policy.
    pub fn policy(&self) -> InvalidUtf8Policy {
        self.policy
    }

    /// Returns the number of bytes retained for an incomplete final scalar.
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Returns the retained incomplete bytes, primarily for diagnostics.
    pub fn pending_bytes(&self) -> &[u8] {
        &self.pending
    }

    /// Decodes another byte fragment.
    ///
    /// Complete valid text is returned immediately. A trailing incomplete
    /// scalar is retained and produces no output until later bytes complete it.
    /// Under [`InvalidUtf8Policy::Strict`], an invalid sequence rejects the
    /// entire fragment and leaves previously pending bytes unchanged.
    pub fn push(&mut self, bytes: &[u8]) -> Result<String, DecodeError> {
        if bytes.is_empty() {
            return Ok(String::new());
        }

        let old_pending_len = self.pending.len();
        let mut input = Vec::with_capacity(old_pending_len + bytes.len());
        input.extend_from_slice(&self.pending);
        input.extend_from_slice(bytes);

        if self.policy == InvalidUtf8Policy::Strict {
            if let Err(error) = std::str::from_utf8(&input) {
                if let Some(error_len) = error.error_len() {
                    return Err(DecodeError::InvalidSequence {
                        valid_up_to: error.valid_up_to(),
                        error_len,
                    });
                }
            }
        }

        let (text, trailing) = decode_available(&input, self.policy);
        self.pending.clear();
        self.pending.extend_from_slice(trailing);
        debug_assert!(self.pending.len() <= 3);
        Ok(text)
    }

    /// Ends the current stream and applies the configured policy to leftovers.
    ///
    /// Replacement mode emits one replacement character for a truncated final
    /// scalar and clears it. Strict mode reports the bytes and preserves them so
    /// a caller may provide more input or call [`Self::reset`].
    pub fn finish(&mut self) -> Result<String, DecodeError> {
        if self.pending.is_empty() {
            return Ok(String::new());
        }

        match self.policy {
            InvalidUtf8Policy::Replace => {
                self.pending.clear();
                Ok("\u{fffd}".to_owned())
            }
            InvalidUtf8Policy::Strict => Err(DecodeError::IncompleteSequence {
                bytes: self.pending.clone(),
            }),
        }
    }

    /// Discards an incomplete scalar and starts a new byte stream.
    pub fn reset(&mut self) {
        self.pending.clear();
    }
}

fn decode_available(input: &[u8], policy: InvalidUtf8Policy) -> (String, &[u8]) {
    let mut output = String::new();
    let mut remaining = input;

    loop {
        match std::str::from_utf8(remaining) {
            Ok(valid) => {
                output.push_str(valid);
                return (output, &[]);
            }
            Err(error) => {
                let valid_up_to = error.valid_up_to();
                // `Utf8Error::valid_up_to` guarantees this prefix. Keep the
                // conversion checked anyway; this path is not performance
                // sensitive and need not introduce unsafe code.
                output.push_str(
                    std::str::from_utf8(&remaining[..valid_up_to])
                        .expect("valid_up_to must delimit valid UTF-8"),
                );

                match error.error_len() {
                    None => return (output, &remaining[valid_up_to..]),
                    Some(error_len) => {
                        debug_assert_eq!(policy, InvalidUtf8Policy::Replace);
                        output.push('\u{fffd}');
                        remaining = &remaining[valid_up_to + error_len..];
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_ascii_immediately() {
        let mut decoder = IncrementalDecoder::new();
        assert_eq!(decoder.push(b"hello").unwrap(), "hello");
        assert_eq!(decoder.pending_len(), 0);
    }

    #[test]
    fn buffers_a_multibyte_scalar_across_every_boundary() {
        let bytes = "\u{1f642}".as_bytes();

        for split in 1..bytes.len() {
            let mut decoder = IncrementalDecoder::new();
            assert_eq!(decoder.push(&bytes[..split]).unwrap(), "");
            assert_eq!(decoder.pending_bytes(), &bytes[..split]);
            assert_eq!(decoder.push(&bytes[split..]).unwrap(), "\u{1f642}");
            assert_eq!(decoder.finish().unwrap(), "");
        }
    }

    #[test]
    fn emits_valid_prefix_and_buffers_only_trailing_scalar() {
        let mut decoder = IncrementalDecoder::new();
        assert_eq!(decoder.push(b"A\xe2\x82").unwrap(), "A");
        assert_eq!(decoder.pending_bytes(), b"\xe2\x82");
        assert_eq!(decoder.push(b"\xacB").unwrap(), "\u{20ac}B");
    }

    #[test]
    fn replacement_policy_distinguishes_invalid_from_incomplete() {
        let mut decoder = IncrementalDecoder::new();
        assert_eq!(decoder.push(b"ok\xfftail").unwrap(), "ok\u{fffd}tail");
        assert_eq!(decoder.pending_len(), 0);

        assert_eq!(decoder.push(b"\xf0\x9f").unwrap(), "");
        assert_eq!(decoder.finish().unwrap(), "\u{fffd}");
        assert_eq!(decoder.pending_len(), 0);
    }

    #[test]
    fn strict_invalid_input_is_transactional() {
        let mut decoder = IncrementalDecoder::with_policy(InvalidUtf8Policy::Strict);
        assert_eq!(decoder.push(b"\xe2").unwrap(), "");

        assert_eq!(
            decoder.push(b"A"),
            Err(DecodeError::InvalidSequence {
                valid_up_to: 0,
                error_len: 1,
            })
        );
        assert_eq!(decoder.pending_bytes(), b"\xe2");

        assert_eq!(decoder.push(b"\x82\xac").unwrap(), "\u{20ac}");
    }

    #[test]
    fn strict_finish_preserves_incomplete_bytes_until_reset() {
        let mut decoder = IncrementalDecoder::with_policy(InvalidUtf8Policy::Strict);
        decoder.push(b"\xf0\x9f\x99").unwrap();
        assert_eq!(
            decoder.finish(),
            Err(DecodeError::IncompleteSequence {
                bytes: b"\xf0\x9f\x99".to_vec(),
            })
        );
        assert_eq!(decoder.pending_len(), 3);
        decoder.reset();
        assert_eq!(decoder.pending_len(), 0);
        assert_eq!(decoder.finish().unwrap(), "");
    }

    #[test]
    fn reset_prevents_bytes_from_crossing_streams() {
        let mut decoder = IncrementalDecoder::new();
        decoder.push(b"\xc3").unwrap();
        decoder.reset();
        assert_eq!(decoder.push(b"x").unwrap(), "x");
    }
}
