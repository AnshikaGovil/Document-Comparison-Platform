# Example policy corpus (C23)

This directory is **deliberately not** the default corpus path. Copy or rename it
to `policy_corpus/` (or point `DOCDIFF_POLICY_CORPUS_DIR` at it) to activate
retrieval:

```bash
cp -r policy_corpus.example policy_corpus
# or
export DOCDIFF_POLICY_CORPUS_DIR=/path/to/your/playbooks
```

**Leaving it inactive is a supported configuration, not a degraded one.**
`design_document.md` §4.5.3 makes zero-corpus usefulness a hard requirement: the
system ships with a general risk taxonomy and a default playbook baked into the
system prompt, and retrieval becomes a no-op. A design that only works after a
customer uploads a playbook never gets adopted.

## What belongs here

Customer-specific policy material, per §4.5.3:

- contract playbooks and negotiation guidance
- standard clause libraries and fallback positions
- risk registers
- prior negotiated positions
- regulatory checklists

**Not** the documents being compared. The model already receives the relevant
spans from the deterministic change record; retrieving the source documents here
would be redundant and would breach the §4.5.4 Layer 0 containment boundary.

## Format

Markdown or plain text. Files are chunked at clause level (~300 tokens) with the
heading path preserved, so structure your playbook with headings:

```markdown
# Liability

## Limitation of Liability
Aggregate liability should be capped at twelve months of fees...
```

Each chunk gets a stable `policy_ref_id` derived from its content, so a citation
in a generated report stays valid across runs. `PolicyRetriever` can write a
manifest mapping every id back to its source file and heading path, which is
what makes a cited reference traceable by a human.
