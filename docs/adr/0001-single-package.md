# 0001 — Single package and explicit boundaries

Status: Proposed. Date: 2026-09-07.

## Context

The first target is one CPU model and the team is learning Rust. The existing
roadmap calls for a small initial package while retaining future backend options.
SOLID requires coherent responsibilities, not an immediate multi-crate framework.

## Decision

Use one Cargo package with a library and thin CLI. Keep implementation modules
private and re-export supported session/engine types. Separate format parsing,
Qwen weight resolution, kernels, mutable request state, and presentation. Use
concrete types and free functions first; extract focused contracts when actual
substitution requires them.

When extracting a workspace, put engine/session coordination in `infen-runtime`.
Keep `infen-core` foundational and concrete backends below runtime. See the
[dependency plan](../design/02-project-structure.md).

## Alternatives and consequences

A crate per component would enforce more compile-time boundaries but multiply
public APIs and integration work while designs are changing. A single undivided
module would simplify imports but obscure responsibilities and state ownership.
The proposed middle ground relies on review to enforce sibling import direction.

## Evidence and revisit trigger

The CLI must use only the public library facade, and a tiny in-memory fixture must
run without file or terminal dependencies. Revisit crate extraction when scalar
parity is stable and independent backends or reuse create a concrete need.
