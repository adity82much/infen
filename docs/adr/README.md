# Architecture decision records

These records capture the proposed baseline design. “Proposed” means specified
for implementation, not validated by a working engine or formally approved by
the team. Update status and evidence as the implementation reaches its gates.

| Record | Status |
|---|---|
| [0001 — Single package and explicit boundaries](0001-single-package.md) | Proposed |
| [0002 — f32 ownership and transactional cache](0002-memory-and-cache.md) | Proposed |
| [0003 — Pin Qwen3-0.6B checkpoint and reference semantics](0003-checkpoint-reference.md) | Accepted |

Create additional records when evidence is available for checkpoint revision and
fixture precision; exact tokenizer/template compatibility; CPU packing/dispatch;
quantization format; CUDA bindings/storage/completion; and multi-GPU partitioning.
No library selection, immutable model revision, or GPU API is settled merely by
appearing as an option in a design guide.

Use this template:

```text
Title and status:
Context / problem:
Decision:
Alternatives considered:
Consequences (correctness, memory, performance, maintenance):
Evidence and acceptance tests:
Revisit trigger:
```
