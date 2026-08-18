"""The generative layer (`design_document.md` §4.5).

**Layer 0 — architectural containment — is the strongest control here, and it is
enforced by module boundaries, not by prompt text.** Nothing in this package may
import a parser or touch a document's bytes. Everything it sees arrives as a
`ChangeSet`, which is the deterministic change record. The model is structurally
incapable of reporting a change the diff engine did not find, because it was
never shown anything else.

Every other control in §4.5.4 is secondary to that one:

* L1 schema constraint      -> `llm.py` (GBNF grammar compiled from JSON Schema)
* L2 evidence binding       -> `validator.py`
* L3 retrieval grounding    -> `rag.py`
* L4 entailment             -> `entailment.py`
* L5 explicit abstention    -> schema field, `report.py`
* L6 regenerate / degrade   -> `report.py`
* L7 deterministic floor    -> `risk.py`
* L8 observability          -> `report.py` generation log
"""
