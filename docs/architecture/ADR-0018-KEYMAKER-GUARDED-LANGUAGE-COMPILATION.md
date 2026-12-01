# ADR-0018 — Guarded natural-language compilation in Keymaker

## Status

Accepted for Keymaker v1.

## Decision

Natural language is an input language, not an execution channel.  Keymaker may
use an AI provider to propose a structured interpretation, but the proposal is
untrusted until it has passed the same deterministic compiler used when no AI
service is available.

The typed `matrix.keymaker.intent.v1` record now carries optional v1-compatible
metadata:

- workflow candidates and confidence;
- method, basis, backend and requested derivative;
- analytical/numerical derivative policy;
- ECP requirement;
- local or remote execution intent and the named remote machine;
- structured issues with `info`, `warning` or `error` severity;
- original source text and proposal provenance.

`execution_authorized` remains identically false.  Commands, SSH requests,
approval flags and executable payloads returned by a language provider are
discarded and recorded as an unsafe proposal.  The provider cannot bypass
workflow resolution, capability resolution or the later confirmation gates.

## Compiler chain

`DeterministicLanguageIntentCompiler` extracts a conservative proposal from a
complete English or Italian request.  It recognizes the scientific workflow,
molecular source, validation request and the common QM qualifiers, then passes
the resulting four-field request through `DeterministicIntentCompiler`.

`GuardedLanguageIntentCompiler` optionally asks an external AI provider for the
same four explicit fields.  It accepts only a mapping of strings, removes
unknown or unsafe fields, and verifies the proposal deterministically.  If the
provider is absent, offline, malformed or raises an exception, the deterministic
language compiler is used without preventing project creation.

## Clarification policy

The compiler never fills a scientifically material field merely to make a
request executable.  It asks a targeted question when:

- the desired result, starting point or validation is absent;
- more than one workflow, backend or method is equally requested;
- analytical and numerical derivative requirements conflict;
- a requested combination is intrinsically inconsistent, such as an orbital
  basis for xTB or an external ECP through the verified eT adapter.

A complete one-shot request proceeds directly to project naming.  A rich but
incomplete request preserves the extracted fields and asks only for the missing
one.  A short request continues through the existing four-question interview.

## Validation

`tests/fixtures/keymaker/language_v1.json` remains the frozen explicit-field
contract.  `tests/fixtures/keymaker/freeform_v1.json` adds complete English and
Italian requests, underspecified requests, incompatible combinations and
remote-execution context.  Both benchmarks require exact workflow status,
exact recipe selection and `execution_authorized=false`.
