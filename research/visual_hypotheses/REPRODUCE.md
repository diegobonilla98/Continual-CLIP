# Reproducing the visual hypothesis experiments

Use the project root and the project's python311 environment. The staged cohort reuses the hashed media manifest and pooled feature archives from the [emerging-product experiment](../emerging_concepts/FINDINGS.md). The controller source screen uses the preserved Wikimedia metadata under `D:/hf/prospective_controller_discovery`. Its independent capture assignments and exact asset hashes are in [the controller manifest](controller_manifest.json). The tests use author and source labels and manual crop coordinates for the controller. No reviewer data is required.

Run in a separate project copy with empty run outputs for fresh inference. Copy the study's Python and Markdown files, the earlier staged feature archives and the pinned controller input media. The generators emit one immutable JSON file per teaching episode. Program output and timings are recorded, and small numerical or timing variations can trigger the raw-text overwrite guard. Retained raw generations can be scored offline with the same model snapshots. The folder named `superseded_tile_reference_parser` preserves an intermediate score whose parser mistakenly accepted label-only tile references. The accepted scoring parser filters these strings.

```powershell
$ProjectPython = 'C:\Users\diego\anaconda3\envs\python311\python.exe'
$env:HF_HOME = 'D:\hf'
& $ProjectPython -m research.visual_hypotheses.download
& $ProjectPython -m research.visual_hypotheses.lineage
& $ProjectPython -m research.visual_hypotheses.enroll
& $ProjectPython -m research.visual_hypotheses.substitute
& $ProjectPython -m research.visual_hypotheses.compile
& $ProjectPython -m research.visual_hypotheses.active_label
& $ProjectPython -m research.visual_hypotheses.verify_visual
& $ProjectPython -m research.visual_hypotheses.retention
& $ProjectPython -m research.visual_hypotheses.controller_sources
& $ProjectPython -m research.visual_hypotheses.controller
& $ProjectPython -m research.visual_hypotheses.foveation
& $ProjectPython -m research.visual_hypotheses.audit
```

The lineage module verifies the local frozen weight files against both the pinned revision and an early public revision. The scoring stages use the latter date as a conservative eligibility gate. The auditor checks exact source IDs, designated capture groups and original-file hashes for overlap. It also checks that the fourth positive was withheld from the generator and binds the output receipts. This covers the stored capture annotations. It cannot establish independent physical units for every staged identity or inspect the generators' pretraining corpora. [Checkpoint receipts](checkpoint_lineage.json) · [Audit](audit_results.json)
