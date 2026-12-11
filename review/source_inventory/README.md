# Source text screening

Snapshot: `02106431f2492fd489ed0aa3065c31960329f716`

All 21 tracked Python source files were fetched in full by exact blob identity and screened for defined review cues. [Files 1–18](part_000.json) · [Files 19–21](part_018.json).

The inventory is a lexical screening aid, not a complete semantic audit, security certification or Python execution. Deserialization, filesystem writes and network calls require context; legitimate training checkpoints, dataset downloads and test fixtures can be flagged. The separate `scripts/audit_research.py` compiles all tracked Python and executes the evidence notebook in an authorized local environment. No private hosted compute was used.
