//! Token selection policies.
//!
//! The initial engine supports deterministic greedy sampling. Stochastic modes
//! belong here only once their validation, reusable workspace, and seeded RNG
//! contracts are defined.

use crate::error::{Error, Result};

/// Configuration for selecting a token from model logits.
///
/// `Greedy` selects the lowest token ID whose logit equals the maximum logit.
/// Every logit must be finite; invalid values are rejected even when they occur
/// after a valid maximum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SamplingConfig {
    /// Deterministic maximum-logit selection.
    #[default]
    Greedy,
}

impl SamplingConfig {
    /// Select a token ID from a complete vocabulary-sized logit vector.
    ///
    /// The successful path performs no allocation. Token IDs use `u32`, matching
    /// the model configuration boundary; a vocabulary may therefore contain at
    /// most `u32::MAX + 1` entries (IDs `0..=u32::MAX`).
    pub fn sample(&self, logits: &[f32]) -> Result<u32> {
        validate_vocab_len(logits.len())?;

        // Validate separately from selection. Besides making the all-finite
        // contract explicit, this prevents a later NaN or infinity from being
        // overlooked after a plausible maximum has already been observed.
        for (token_id, &logit) in logits.iter().enumerate() {
            if !logit.is_finite() {
                return Err(Error::Numeric(format!(
                    "logit for token {token_id} is not finite"
                )));
            }
        }

        match self {
            Self::Greedy => Ok(greedy(logits)),
        }
    }
}

fn validate_vocab_len(vocab_len: usize) -> Result<()> {
    if vocab_len == 0 {
        return Err(Error::InvalidTensor(
            "cannot sample from an empty logit vector".to_owned(),
        ));
    }

    // On 32-bit targets every possible slice length already fits this token-ID
    // representation, and the addition itself is not representable as usize.
    if let Some(max_vocab_len) = (u32::MAX as usize).checked_add(1)
        && vocab_len > max_vocab_len
    {
        return Err(Error::InvalidTensor(format!(
            "logit vector length {vocab_len} exceeds the u32 token-ID space"
        )));
    }

    Ok(())
}

fn greedy(logits: &[f32]) -> u32 {
    // `sample` validated non-emptiness, finiteness, and representability first.
    let mut best_token = 0usize;
    let mut best_logit = logits[0];

    for (token_id, &logit) in logits.iter().enumerate().skip(1) {
        // Deliberately do not update on equality: iteration is in ascending token
        // order, so this preserves the lowest token ID among tied maxima.
        if logit > best_logit {
            best_token = token_id;
            best_logit = logit;
        }
    }

    u32::try_from(best_token).expect("validated vocabulary length makes token ID fit u32")
}

#[cfg(test)]
mod tests {
    use super::*;

    const GREEDY: SamplingConfig = SamplingConfig::Greedy;

    #[test]
    fn selects_unique_maximum() {
        assert_eq!(GREEDY.sample(&[0.25, 4.0, 1.5]).unwrap(), 1);
    }

    #[test]
    fn selects_lowest_token_id_on_equal_maxima() {
        assert_eq!(GREEDY.sample(&[1.0, 7.0, 7.0, 3.0, 7.0]).unwrap(), 1);
    }

    #[test]
    fn handles_all_negative_logits() {
        assert_eq!(GREEDY.sample(&[-9.0, -2.5, -2.5, -8.0]).unwrap(), 1);
    }

    #[test]
    fn treats_positive_and_negative_zero_as_an_equal_maximum() {
        assert_eq!(GREEDY.sample(&[-0.0, 0.0, -1.0]).unwrap(), 0);
    }

    #[test]
    fn supports_a_single_logit() {
        assert_eq!(GREEDY.sample(&[-123.0]).unwrap(), 0);
    }

    #[test]
    fn rejects_empty_logits() {
        let error = GREEDY.sample(&[]).unwrap_err();
        assert!(matches!(error, Error::InvalidTensor(_)));
        assert!(error.to_string().contains("empty"));
    }

    #[test]
    fn rejects_nan_after_a_valid_maximum() {
        let error = GREEDY.sample(&[10.0, 2.0, f32::NAN]).unwrap_err();
        assert!(matches!(error, Error::Numeric(_)));
        assert!(error.to_string().contains("token 2"));
    }

    #[test]
    fn rejects_positive_infinity_after_a_valid_maximum() {
        let error = GREEDY.sample(&[10.0, 2.0, f32::INFINITY]).unwrap_err();
        assert!(matches!(error, Error::Numeric(_)));
        assert!(error.to_string().contains("token 2"));
    }

    #[test]
    fn rejects_negative_infinity_before_a_valid_maximum() {
        let error = GREEDY.sample(&[f32::NEG_INFINITY, 10.0, 2.0]).unwrap_err();
        assert!(matches!(error, Error::Numeric(_)));
        assert!(error.to_string().contains("token 0"));
    }

    #[test]
    fn rejects_each_kind_of_nonfinite_value() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(GREEDY.sample(&[value]), Err(Error::Numeric(_))));
        }
    }

    #[test]
    fn default_configuration_is_greedy() {
        assert_eq!(SamplingConfig::default(), SamplingConfig::Greedy);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn rejects_vocabularies_larger_than_u32_token_space_without_allocating_one() {
        let too_large = (u32::MAX as usize) + 2;
        let error = validate_vocab_len(too_large).unwrap_err();
        assert!(matches!(error, Error::InvalidTensor(_)));
        assert!(error.to_string().contains("u32 token-ID space"));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn accepts_the_largest_vocab_representable_by_u32_tokens() {
        let largest_valid = (u32::MAX as usize) + 1;
        assert!(validate_vocab_len(largest_valid).is_ok());
    }
}
