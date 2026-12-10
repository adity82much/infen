//! Qwen3's deterministic byte-level BPE core.
//!
//! Qwen3 uses the GPT-2 byte-to-Unicode alphabet, NFC normalization, and the
//! regex below before applying ranked BPE merges.  Keeping those three details
//! here (rather than relying on a platform tokenizer) makes token IDs stable.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::Path;

use fancy_regex::Regex;
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use unicode_normalization::UnicodeNormalization;

/// Exact split expression embedded in the pinned Qwen3 tokenizer.
pub const QWEN3_PRETOKEN_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Failure while reading or applying BPE assets.
#[derive(Debug, thiserror::Error)]
pub enum BpeError {
    #[error("I/O error while {context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid tokenizer asset: {0}")]
    InvalidAsset(String),
    #[error("invalid tokenization input: {0}")]
    InvalidInput(String),
}

pub type Result<T> = std::result::Result<T, BpeError>;

/// Controls how strings marked `special` in `tokenizer.json` are handled.
///
/// Non-special added tokens are always recognized, matching Hugging Face's
/// added-token behavior. `AsText` leaves special-looking text for ordinary BPE.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpecialTokenPolicy {
    AsText,
    Allow,
    Reject,
}

/// An entry from `tokenizer.json`'s `added_tokens` table.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct AddedToken {
    pub id: u32,
    pub content: String,
    #[serde(default)]
    pub single_word: bool,
    #[serde(default)]
    pub lstrip: bool,
    #[serde(default)]
    pub rstrip: bool,
    #[serde(default)]
    pub normalized: bool,
    #[serde(default)]
    pub special: bool,
}

/// Immutable validated BPE tables.
#[derive(Debug)]
pub struct ByteLevelBpe {
    token_to_id: HashMap<String, u32>,
    id_to_token: Vec<Option<String>>,
    merge_ranks: HashMap<(String, String), usize>,
    added_tokens: Vec<AddedToken>,
    added_by_id: HashMap<u32, usize>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    pretokenizer: Regex,
}

impl ByteLevelBpe {
    /// Load and cross-check `vocab.json`, `merges.txt`, and `tokenizer.json` in
    /// a Hugging Face tokenizer directory.
    pub fn load(directory: impl AsRef<Path>) -> Result<Self> {
        let directory = directory.as_ref();
        let vocab = read_asset(&directory.join("vocab.json"))?;
        let merges = read_asset(&directory.join("merges.txt"))?;
        let tokenizer = read_asset(&directory.join("tokenizer.json"))?;
        Self::from_assets(&vocab, &merges, Some(&tokenizer))
    }

    /// Build from asset text. Supplying `tokenizer_json` enables validation of
    /// Qwen's normalization/pretokenization/decoder settings and added tokens.
    pub fn from_assets(
        vocab_json: &str,
        merges_txt: &str,
        tokenizer_json: Option<&str>,
    ) -> Result<Self> {
        let StrictVocab(token_to_id) = serde_json::from_str::<StrictVocab>(vocab_json)
            .map_err(|error| BpeError::InvalidAsset(format!("invalid vocab.json: {error}")))?;
        if token_to_id.is_empty() {
            return Err(invalid("vocab.json is empty"));
        }

        let (byte_encoder, byte_decoder) = byte_unicode_tables();
        let mut seen_ids = HashMap::<u32, &str>::with_capacity(token_to_id.len());
        let mut max_id = 0u32;
        for (token, &id) in &token_to_id {
            if token.is_empty() {
                return Err(invalid("vocab.json contains an empty token"));
            }
            if let Some(previous) = seen_ids.insert(id, token) {
                return Err(invalid(format!(
                    "vocab ID {id} is assigned to both {previous:?} and {token:?}"
                )));
            }
            for character in token.chars() {
                if !byte_decoder.contains_key(&character) {
                    return Err(invalid(format!(
                        "vocab token {token:?} contains non-byte-alphabet character {character:?}"
                    )));
                }
            }
            max_id = max_id.max(id);
        }
        let expected_len = usize::try_from(max_id)
            .ok()
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| invalid("vocab ID range does not fit in memory"))?;
        if expected_len != token_to_id.len() {
            return Err(invalid(format!(
                "vocab IDs must be contiguous from 0 through {max_id}"
            )));
        }

        let merge_ranks = parse_merges(merges_txt, &token_to_id)?;
        let added_tokens = match tokenizer_json {
            Some(json) => parse_tokenizer_json(json, &token_to_id, &merge_ranks)?,
            None => Vec::new(),
        };

        let total_len = added_tokens.iter().map(|token| token.id).max().unwrap_or(max_id);
        let total_len = usize::try_from(total_len)
            .ok()
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| invalid("token ID range does not fit in memory"))?;
        let mut id_to_token = vec![None; total_len];
        for (token, &id) in &token_to_id {
            id_to_token[id as usize] = Some(token.clone());
        }
        let mut added_by_id = HashMap::with_capacity(added_tokens.len());
        let mut added_contents = HashSet::with_capacity(added_tokens.len());
        for (index, token) in added_tokens.iter().enumerate() {
            if token.content.is_empty() {
                return Err(invalid("added token content must not be empty"));
            }
            if !added_contents.insert(token.content.as_str()) {
                return Err(invalid(format!(
                    "duplicate added-token content {:?}", token.content
                )));
            }
            if token_to_id.contains_key(&token.content) {
                return Err(invalid(format!(
                    "added token {:?} duplicates a base-vocabulary token",
                    token.content
                )));
            }
            let slot = id_to_token
                .get_mut(token.id as usize)
                .ok_or_else(|| invalid(format!("added token ID {} is out of range", token.id)))?;
            if slot.is_some() || added_by_id.insert(token.id, index).is_some() {
                return Err(invalid(format!("duplicate token ID {}", token.id)));
            }
            // Added-token IDs need not be contiguous in the generic format.
            *slot = Some(token.content.clone());
        }

        let pretokenizer = Regex::new(QWEN3_PRETOKEN_PATTERN)
            .map_err(|error| invalid(format!("Qwen pretokenizer regex is invalid: {error}")))?;
        Ok(Self {
            token_to_id,
            id_to_token,
            merge_ranks,
            added_tokens,
            added_by_id,
            byte_encoder,
            byte_decoder,
            pretokenizer,
        })
    }

    pub fn vocab_len(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn base_vocab_len(&self) -> usize {
        self.token_to_id.len()
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied().or_else(|| {
            self.added_tokens
                .iter()
                .find(|added| added.content == token)
                .map(|added| added.id)
        })
    }

    pub fn token(&self, id: u32) -> Option<&str> {
        self.id_to_token
            .get(id as usize)
            .and_then(Option::as_deref)
    }

    pub fn special_token_id(&self, content: &str) -> Option<u32> {
        self.added_tokens
            .iter()
            .find(|token| token.special && token.content == content)
            .map(|token| token.id)
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.added_by_id
            .get(&id)
            .is_some_and(|&index| self.added_tokens[index].special)
    }

    pub fn added_tokens(&self) -> &[AddedToken] {
        &self.added_tokens
    }

    /// Encode text with the selected special-token policy.
    pub fn encode(&self, text: &str, policy: SpecialTokenPolicy) -> Result<Vec<u32>> {
        let mut output = Vec::new();
        let mut cursor = 0;
        while cursor < text.len() {
            let Some((start, end, added)) = self.next_added(text, cursor, policy) else {
                self.encode_ordinary(&text[cursor..], &mut output)?;
                break;
            };
            self.encode_ordinary(&text[cursor..start], &mut output)?;
            if added.special && policy == SpecialTokenPolicy::Reject {
                return Err(BpeError::InvalidInput(format!(
                    "special token {:?} is not permitted", added.content
                )));
            }
            output.push(added.id);
            cursor = end;
        }
        // The loop is skipped for empty input, correctly producing no tokens.
        Ok(output)
    }

    /// Decode to raw bytes. This preserves UTF-8 scalars split across tokens.
    pub fn decode_bytes(&self, ids: &[u32], skip_special: bool) -> Result<Vec<u8>> {
        let mut output = Vec::new();
        for &id in ids {
            if let Some(&index) = self.added_by_id.get(&id) {
                let added = &self.added_tokens[index];
                if !(skip_special && added.special) {
                    output.extend_from_slice(added.content.as_bytes());
                }
                continue;
            }
            let token = self
                .token(id)
                .ok_or_else(|| BpeError::InvalidInput(format!("unknown token ID {id}")))?;
            for character in token.chars() {
                let byte = self.byte_decoder.get(&character).ok_or_else(|| {
                    invalid(format!("token ID {id} contains an invalid byte symbol"))
                })?;
                output.push(*byte);
            }
        }
        Ok(output)
    }

    /// Decode as UTF-8, rejecting an incomplete or invalid final byte sequence.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        String::from_utf8(self.decode_bytes(ids, skip_special)?)
            .map_err(|error| BpeError::InvalidInput(format!("decoded bytes are not UTF-8: {error}")))
    }

    fn next_added<'a>(
        &'a self,
        text: &str,
        cursor: usize,
        policy: SpecialTokenPolicy,
    ) -> Option<(usize, usize, &'a AddedToken)> {
        self.added_tokens
            .iter()
            .filter(|token| !(token.special && policy == SpecialTokenPolicy::AsText))
            .filter_map(|token| {
                text[cursor..]
                    .find(&token.content)
                    .map(|relative| (cursor + relative, token))
            })
            .min_by(|(start_a, a), (start_b, b)| {
                start_a
                    .cmp(start_b)
                    .then_with(|| b.content.len().cmp(&a.content.len()))
                    .then_with(|| a.id.cmp(&b.id))
            })
            .map(|(start, token)| (start, start + token.content.len(), token))
    }

    fn encode_ordinary(&self, text: &str, output: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let normalized: String = text.nfc().collect();
        let mut covered = 0;
        for found in self.pretokenizer.find_iter(&normalized) {
            let found = found.map_err(|error| {
                BpeError::InvalidInput(format!("pretokenizer regex failed: {error}"))
            })?;
            if found.start() != covered {
                return Err(BpeError::InvalidInput(format!(
                    "pretokenizer left bytes {covered}..{} unmatched",
                    found.start()
                )));
            }
            covered = found.end();
            self.encode_piece(found.as_str(), output)?;
        }
        if covered != normalized.len() {
            return Err(BpeError::InvalidInput(format!(
                "pretokenizer left bytes {covered}..{} unmatched",
                normalized.len()
            )));
        }
        Ok(())
    }

    fn encode_piece(&self, piece: &str, output: &mut Vec<u32>) -> Result<()> {
        let mut symbols: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&byte| self.byte_encoder[byte as usize].to_string())
            .collect();
        while symbols.len() > 1 {
            let best = symbols
                .windows(2)
                .filter_map(|pair| {
                    self.merge_ranks
                        .get(&(pair[0].clone(), pair[1].clone()))
                        .map(|&rank| (rank, pair[0].as_str(), pair[1].as_str()))
                })
                .min_by_key(|(rank, _, _)| *rank)
                .map(|(_, left, right)| (left.to_owned(), right.to_owned()));
            let Some((best_left, best_right)) = best else {
                break;
            };

            // A BPE step replaces every non-overlapping occurrence of the
            // selected pair at once. Merging just the first occurrence can
            // change the next best pair for inputs such as four equal symbols.
            let mut merged = Vec::with_capacity(symbols.len());
            let mut index = 0;
            while index < symbols.len() {
                if index + 1 < symbols.len()
                    && symbols[index] == best_left
                    && symbols[index + 1] == best_right
                {
                    merged.push(format!("{}{}", symbols[index], symbols[index + 1]));
                    index += 2;
                } else {
                    merged.push(std::mem::take(&mut symbols[index]));
                    index += 1;
                }
            }
            symbols = merged;
        }
        for symbol in symbols {
            let id = self.token_to_id.get(&symbol).ok_or_else(|| {
                invalid(format!("BPE result {symbol:?} is absent from vocab.json"))
            })?;
            output.push(*id);
        }
        Ok(())
    }
}

fn read_asset(path: &Path) -> Result<String> {
    fs::read_to_string(path).map_err(|source| BpeError::Io {
        context: format!("reading {}", path.display()),
        source,
    })
}

fn invalid(message: impl Into<String>) -> BpeError {
    BpeError::InvalidAsset(message.into())
}

fn parse_merges(
    text: &str,
    vocab: &HashMap<String, u32>,
) -> Result<HashMap<(String, String), usize>> {
    let mut ranks = HashMap::new();
    let mut rank = 0usize;
    for (line_index, raw) in text.lines().enumerate() {
        let line_number = line_index + 1;
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if line_number == 1 && line == "#version: 0.2" {
            continue;
        }
        if line.is_empty() {
            return Err(invalid(format!("empty merge at line {line_number}")));
        }
        let mut fields = line.split(' ');
        let left = fields.next().unwrap();
        let right = fields.next().ok_or_else(|| {
            invalid(format!("merge at line {line_number} does not contain two tokens"))
        })?;
        if left.is_empty() || right.is_empty() || fields.next().is_some() {
            return Err(invalid(format!(
                "merge at line {line_number} must contain exactly two non-empty tokens"
            )));
        }
        if !vocab.contains_key(left) || !vocab.contains_key(right) {
            return Err(invalid(format!(
                "merge at line {line_number} references a token absent from vocab.json"
            )));
        }
        let merged = format!("{left}{right}");
        if !vocab.contains_key(&merged) {
            return Err(invalid(format!(
                "merge result {merged:?} at line {line_number} is absent from vocab.json"
            )));
        }
        let pair = (left.to_owned(), right.to_owned());
        if ranks.insert(pair, rank).is_some() {
            return Err(invalid(format!("duplicate merge at line {line_number}")));
        }
        rank += 1;
    }
    Ok(ranks)
}

#[derive(Deserialize)]
struct TokenizerFile {
    normalizer: TypedComponent,
    pre_tokenizer: PreTokenizer,
    decoder: ByteLevelComponent,
    model: TokenizerModel,
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
}

#[derive(Deserialize)]
struct TypedComponent {
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Deserialize)]
struct PreTokenizer {
    #[serde(rename = "type")]
    kind: String,
    pretokenizers: Vec<serde_json::Value>,
}

#[derive(Deserialize)]
struct ByteLevelComponent {
    #[serde(rename = "type")]
    kind: String,
    add_prefix_space: bool,
    trim_offsets: bool,
    use_regex: bool,
}

#[derive(Deserialize)]
struct TokenizerModel {
    #[serde(rename = "type")]
    kind: String,
    dropout: Option<f64>,
    unk_token: Option<String>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    fuse_unk: bool,
    byte_fallback: bool,
    vocab: HashMap<String, u32>,
    merges: Vec<(String, String)>,
}

fn parse_tokenizer_json(
    json: &str,
    vocab: &HashMap<String, u32>,
    ranks: &HashMap<(String, String), usize>,
) -> Result<Vec<AddedToken>> {
    let file: TokenizerFile = serde_json::from_str(json)
        .map_err(|error| invalid(format!("invalid tokenizer.json: {error}")))?;
    if file.normalizer.kind != "NFC" {
        return Err(invalid("tokenizer normalizer must be NFC"));
    }
    if file.pre_tokenizer.kind != "Sequence" || file.pre_tokenizer.pretokenizers.len() != 2 {
        return Err(invalid("tokenizer pre_tokenizer must be the Qwen two-part sequence"));
    }
    validate_split(&file.pre_tokenizer.pretokenizers[0])?;
    validate_byte_level_value(&file.pre_tokenizer.pretokenizers[1], "pretokenizer")?;
    if file.decoder.kind != "ByteLevel"
        || file.decoder.add_prefix_space
        || file.decoder.trim_offsets
        || file.decoder.use_regex
    {
        return Err(invalid("tokenizer decoder must be untrimmed ByteLevel without regex"));
    }
    if file.model.kind != "BPE"
        || file.model.dropout.is_some()
        || file.model.unk_token.is_some()
        || file.model.continuing_subword_prefix.as_deref().unwrap_or("") != ""
        || file.model.end_of_word_suffix.as_deref().unwrap_or("") != ""
        || file.model.fuse_unk
        || file.model.byte_fallback
    {
        return Err(invalid("tokenizer model has unsupported BPE settings"));
    }
    if &file.model.vocab != vocab {
        return Err(invalid("tokenizer.json vocabulary differs from vocab.json"));
    }
    if file.model.merges.len() != ranks.len()
        || file
            .model
            .merges
            .iter()
            .enumerate()
            .any(|(rank, pair)| ranks.get(pair) != Some(&rank))
    {
        return Err(invalid("tokenizer.json merges differ from merges.txt"));
    }
    for token in &file.added_tokens {
        if token.single_word || token.lstrip || token.rstrip || token.normalized {
            return Err(invalid(format!(
                "added token {:?} uses unsupported matching flags",
                token.content
            )));
        }
    }
    Ok(file.added_tokens)
}

fn validate_split(value: &serde_json::Value) -> Result<()> {
    let object = value.as_object().ok_or_else(|| invalid("Split pretokenizer is not an object"))?;
    let regex = object
        .get("pattern")
        .and_then(|pattern| pattern.get("Regex"))
        .and_then(serde_json::Value::as_str);
    if object.get("type").and_then(serde_json::Value::as_str) != Some("Split")
        || regex != Some(QWEN3_PRETOKEN_PATTERN)
        || object.get("behavior").and_then(serde_json::Value::as_str) != Some("Isolated")
        || object.get("invert").and_then(serde_json::Value::as_bool) != Some(false)
    {
        return Err(invalid("tokenizer Split pretokenizer does not match Qwen3"));
    }
    Ok(())
}

fn validate_byte_level_value(value: &serde_json::Value, name: &str) -> Result<()> {
    let parsed: ByteLevelComponent = serde_json::from_value(value.clone())
        .map_err(|error| invalid(format!("invalid ByteLevel {name}: {error}")))?;
    if parsed.kind != "ByteLevel"
        || parsed.add_prefix_space
        || parsed.trim_offsets
        || parsed.use_regex
    {
        return Err(invalid(format!(
            "{name} must be untrimmed ByteLevel without prefix space or regex"
        )));
    }
    Ok(())
}

fn byte_unicode_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bytes: Vec<u16> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .map(u16::from)
        .collect();
    let mut codepoints = bytes.clone();
    let original: HashSet<u16> = bytes.iter().copied().collect();
    let mut extra = 0u16;
    for byte in 0u16..=255 {
        if !original.contains(&byte) {
            bytes.push(byte);
            codepoints.push(256 + extra);
            extra += 1;
        }
    }
    let mut encoder = ['\0'; 256];
    let mut decoder = HashMap::with_capacity(256);
    for (byte, codepoint) in bytes.into_iter().zip(codepoints) {
        let character = char::from_u32(u32::from(codepoint)).expect("GPT-2 map is valid Unicode");
        encoder[byte as usize] = character;
        decoder.insert(character, byte as u8);
    }
    (encoder, decoder)
}

struct StrictVocab(HashMap<String, u32>);

impl<'de> Deserialize<'de> for StrictVocab {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct StrictVocabVisitor;
        impl<'de> Visitor<'de> for StrictVocabVisitor {
            type Value = StrictVocab;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a token-to-ID object without duplicate keys")
            }
            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut vocab = HashMap::with_capacity(map.size_hint().unwrap_or(0));
                while let Some((token, id)) = map.next_entry::<String, u32>()? {
                    if vocab.insert(token.clone(), id).is_some() {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate vocab token {token:?}"
                        )));
                    }
                }
                Ok(StrictVocab(vocab))
            }
        }
        deserializer.deserialize_map(StrictVocabVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> ByteLevelBpe {
        // IDs cover every byte symbol so arbitrary Unicode can fall back to bytes.
        let (encoder, _) = byte_unicode_tables();
        let mut vocab = serde_json::Map::new();
        for (id, character) in encoder.iter().enumerate() {
            vocab.insert(character.to_string(), serde_json::Value::from(id as u64));
        }
        let mut next = 256u64;
        for token in ["h", "e", "he", "l", "hel", "hell", "o", "hello", "Ġ", "Ġw", "Ġwo"] {
            if !vocab.contains_key(token) {
                vocab.insert(token.to_owned(), serde_json::Value::from(next));
                next += 1;
            }
        }
        let merges = "#version: 0.2\nh e\nhe l\nhel l\nhell o\nĠ w\nĠw o\n";
        ByteLevelBpe::from_assets(&serde_json::Value::Object(vocab).to_string(), merges, None)
            .unwrap()
    }

    #[test]
    fn byte_map_is_a_bijection() {
        let (encoder, decoder) = byte_unicode_tables();
        assert_eq!(decoder.len(), 256);
        for byte in 0u8..=255 {
            assert_eq!(decoder[&encoder[byte as usize]], byte);
        }
        assert_eq!(encoder[b' ' as usize], 'Ġ');
        assert_eq!(encoder[b'\n' as usize], 'Ċ');
    }

    #[test]
    fn ranked_merges_and_round_trip_work() {
        let tokenizer = tiny();
        let ids = tokenizer.encode("hello wo", SpecialTokenPolicy::AsText).unwrap();
        assert_eq!(tokenizer.decode(&ids, false).unwrap(), "hello wo");
        assert_eq!(tokenizer.token(ids[0]), Some("hello"));
        assert_eq!(tokenizer.token(ids[1]), Some("Ġwo"));
    }

    #[test]
    fn nfc_normalization_matches_qwen() {
        let tokenizer = tiny();
        assert_eq!(
            tokenizer.encode("e\u{301}", SpecialTokenPolicy::AsText).unwrap(),
            tokenizer.encode("é", SpecialTokenPolicy::AsText).unwrap()
        );
    }

    #[test]
    fn arbitrary_utf8_round_trips_as_bytes() {
        let tokenizer = tiny();
        let text = "雪 👩🏽‍💻\n";
        let ids = tokenizer.encode(text, SpecialTokenPolicy::AsText).unwrap();
        assert_eq!(tokenizer.decode_bytes(&ids, false).unwrap(), text.as_bytes());
    }

    #[test]
    fn duplicate_vocab_keys_and_ids_are_rejected() {
        assert!(ByteLevelBpe::from_assets(r#"{"a":0,"a":1}"#, "", None).is_err());
        assert!(ByteLevelBpe::from_assets(r#"{"a":0,"b":0}"#, "", None).is_err());
    }

    #[test]
    fn malformed_and_duplicate_merges_are_rejected() {
        let vocab = r#"{"a":0,"b":1,"ab":2}"#;
        assert!(ByteLevelBpe::from_assets(vocab, "a\n", None).is_err());
        assert!(ByteLevelBpe::from_assets(vocab, "a b\na b\n", None).is_err());
        assert!(ByteLevelBpe::from_assets(vocab, "a c\n", None).is_err());
    }

    #[test]
    fn pinned_assets_have_expected_metadata_when_present() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "checkpoints/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca",
        );
        if !path.join("tokenizer.json").is_file() {
            return;
        }
        let tokenizer = ByteLevelBpe::load(path).unwrap();
        assert_eq!(tokenizer.base_vocab_len(), 151_643);
        assert_eq!(tokenizer.vocab_len(), 151_669);
        assert_eq!(tokenizer.special_token_id("<|im_start|>"), Some(151_644));
        assert_eq!(tokenizer.special_token_id("<|im_end|>"), Some(151_645));
        assert_eq!(tokenizer.added_tokens().len(), 26);
        assert_eq!(
            tokenizer
                .encode("Hello world\né", SpecialTokenPolicy::AsText)
                .unwrap(),
            [9707, 1879, 198, 963]
        );
        assert_eq!(
            tokenizer
                .encode("e\u{301}", SpecialTokenPolicy::AsText)
                .unwrap(),
            [963]
        );
        assert_eq!(
            tokenizer
                .encode("<|im_start|>Hello", SpecialTokenPolicy::Allow)
                .unwrap(),
            [151_644, 9707]
        );
        assert!(
            tokenizer
                .encode("<|im_start|>", SpecialTokenPolicy::Reject)
                .is_err()
        );
        assert!(!tokenizer
            .encode("<|im_start|>", SpecialTokenPolicy::AsText)
            .unwrap()
            .contains(&151_644));
    }
}
