# Generated data

Run `invoice-extractor generate` from the repository root to create `generated/`.

The generated files are intentionally ignored by Git. The generator records split seeds, layout IDs, file counts, and SHA-256 hashes in `manifest.json`. The train, validation, IID test, and OOD test use independent deterministic seeds. Training and validation use layout families 01–12. Test IID uses fresh records on those familiar layouts. Test OOD uses layout families 13–16, excluded from training and few-shot examples.

All records, names, invoice references, and `SYNTH-GST-...` identifiers are fictional. Do not put real invoices or personal/business data into these files.

