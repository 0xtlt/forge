<!--
Review capacity is limited, and meeting the requirements does not guarantee review
or merging. Solve one underlying problem.
The same requirements apply to drafts. Draft status does not defer triage or closure.
Use a conventional commit title in plain language, such as "fix(x86_64): preserve callee-saved registers across tail calls".
-->

## Problem

<!-- Explain the problem in a sentence or two. Include expected behavior and
reproduction steps, target triple, or optimization level where relevant. -->

## Change

<!-- Explain how this fixes the problem. If it spans multiple crates or backends,
explain why those changes are needed for the same fix. Split independent fixes. -->

## Scope and approval

<!-- Link the triaged issue with explicit maintainer approval of direction and
scope, including the approval comment when applicable. For a very small, focused
fix of an obvious bug, explain why it qualifies without a prior issue.
For focused configuration of an established capability, explain what already exists,
what the option controls, and why its effects stay within that capability. Adding a
setting alone is not a new feature or an approval exemption; broader workflow or
behavior changes still need approval. Scope and verification requirements still apply.
There is no line-count or file-count cutoff. -->

## Verification

<!-- Describe the focused compiler tests, repros, target triples, optimization
levels, or benchmarks you ran and the observed results for the changed behavior.
State anything you could not check (for example, untested target architectures
or platforms). "Tests pass" alone is insufficient; broad repo-wide checks are not
required unless relevant. -->
