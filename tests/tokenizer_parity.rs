use std::path::PathBuf;

use infen::{SpecialTokenPolicy, Tokenizer};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Fixture {
    oracle: Oracle,
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
struct Oracle {
    implementation: String,
    version: String,
    tokenizer_json_sha256: String,
    add_special_tokens: bool,
}

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    text: String,
    ids: Vec<u32>,
}

#[test]
#[ignore = "requires the separately downloaded pinned tokenizer assets"]
fn matches_pinned_hugging_face_tokenizer_corpus() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let model = root.join(
        "checkpoints/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca",
    );
    assert!(
        model.join("tokenizer.json").is_file(),
        "download the pinned checkpoint with tools/reference/download_checkpoint.sh"
    );

    let fixture: Fixture = serde_json::from_str(include_str!(
        "fixtures/qwen3-tokenizer-parity.json"
    ))
    .unwrap();
    assert_eq!(fixture.oracle.implementation, "huggingface/tokenizers");
    assert_eq!(fixture.oracle.version, "0.21.4");
    assert_eq!(
        fixture.oracle.tokenizer_json_sha256,
        "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    );
    assert!(!fixture.oracle.add_special_tokens);

    let tokenizer = Tokenizer::load(model).unwrap();
    for case in fixture.cases {
        let actual: Vec<u32> = tokenizer
            .encode(&case.text, SpecialTokenPolicy::Allow)
            .unwrap()
            .into_iter()
            .map(Into::into)
            .collect();
        assert_eq!(actual, case.ids, "tokenizer mismatch in case {}", case.name);
    }
}
