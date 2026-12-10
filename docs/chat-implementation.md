# Embedded chat TUI

Implemented after the three-agent performance investigation/optimization phase.
No Git repository was initialized and no commits were made, as requested.
Performance evidence is separate in [optimization-results.md](optimization-results.md).

## Boundaries

- `src/bin/infen.rs`: chat command/default shorthand, shared model/backend
  options, unchanged raw `generate` behavior, usage validation.
- `src/bin/infen/chat.rs`: terminal guard, Unicode editor, streaming conversation
  view, bounded worker channel, chat template and context-window management.
- `src/session.rs`: `prefill_cancellable` checks cancellation between internal
  chunks and before publishing ready state. Cancellation resets logical cache
  state; invalid requests still validate first. Existing `prefill` delegates with
  cancellation disabled and retains its public contract.
- `tools/chat_smoke.py`: opt-in real-checkpoint Linux PTY test, standard-library
  Python only. This is a developer test, not a runtime dependency.

The application loads one engine and reuses one session's allocations, but resets
and prefills the complete retained chat context each turn. It does not yet reuse
cross-turn KV prefixes. There is no tool execution, remote inference service,
chat persistence, or background daemon. Weights are external to the executable;
Vulkan builds require the operating system's GPU driver.

## Validation on this server

- Default-feature all-target tests: **154 passed**, opt-in tests ignored.
- All-feature all-target tests: **236 passed**, opt-in tests ignored.
- Explicit serial software-Vulkan tests: **11 passed**, including cancellation
  at initial, intermediate and final prefill boundaries followed by successful
  retry. This is not Radeon hardware evidence.
- Real-checkpoint PTY test: loaded CPU optimized/4, streamed a greeting, retained
  the name Ada across turns, accepted multiline bracketed paste without sending,
  cancelled while generating, resized, cleared chat and exited successfully.
  Full termios state and alternate-screen restoration were checked.
- Piped chat invocation correctly rejected before model loading, with advice to
  use `generate`.
- Model-load failure in a PTY exited with failure and restored full terminal
  settings and the alternate screen. Raw CPU generation also completed normally.
- The final CPU+Vulkan executable at `target/release/infen` passed the same
  real-checkpoint PTY smoke test.

The real model replied `Hello, Ada! How can I assist you today?` and then
`My name is Ada.` when asked the name again. Those outputs demonstrate transport
and conversation retention, not broad model-quality acceptance.

## Reproduction

```sh
cargo test --all-targets
cargo test --all-targets --all-features
cargo test --lib --features vulkan backend::vulkan -- --ignored --test-threads=1
cargo build --release --features vulkan --bin infen
python3 tools/chat_smoke.py target/release/infen checkpoints/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca
```

This environment used repository-local Cargo caches/targets (see the performance
report). Terminal captures are in `target/chat-smoke-screens.json`; raw output
is in `target/chat-smoke.raw`. The PTY test exercises CPU inference even when the
binary is compiled with Vulkan. Actual Radeon chat and throughput must still be
checked on the laptop.
