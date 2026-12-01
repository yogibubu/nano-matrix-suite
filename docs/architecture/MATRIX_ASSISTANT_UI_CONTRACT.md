# MATRIX assistant interface contract

## Purpose

KEYMAKER and LIBRARIAN use the same interaction grammar even though they own
different scientific objects. Their common contract is identified in the DOM
as `matrix-assistant-shell-v1`.

## Shared shell

Both applications provide:

1. a persistent top bar with identity, modes and global actions;
2. a left identity panel with avatar, role and current-state summary;
3. a conversation-first working area;
4. explicit cards for every available next action;
5. a persistent composer that never becomes the only possible continuation;
6. contextual actions after every completed operation;
7. progressive disclosure of specialist controls.

The accent colour identifies the assistant—cyan for KEYMAKER and green for
LIBRARIAN—while spacing, typography, hierarchy, interaction states and
responsive behaviour remain aligned.

## Object continuity

An operation produces or selects an active object. KEYMAKER retains the
current molecule, geometry or MATRIX project; LIBRARIAN retains the current
collection and publication selection. Subsequent actions operate on that
object until the user explicitly replaces it.

## Navigation

KEYMAKER is the GUI router for MATRIX. It exposes the registered scientific
modules and launches their native windows with the active artifact whenever
one is available. Readiness is shown separately from launchability: a module
may open to request missing data without terminating the current KEYMAKER
session.

## Evolution rule

New common operations must be represented by the same visual pattern and
wording in both applications. Application-specific capabilities may extend
the contextual action set but must not replace it with a single mandatory
next step.
