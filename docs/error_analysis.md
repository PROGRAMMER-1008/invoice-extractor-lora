# Error analysis: exploratory run `20261119T153923Z`

## Scope and outcome

This review uses the frozen, layout-balanced 32-per-split subset. It does not change the prompt, generator, or training data. The benchmark wrote raw responses before parsing.

- **Zero-shot:** 64/64 outputs were syntactically valid JSON, but 0/64 matched the strict invoice schema. Every parsed object lacked `schema_version`, nested `vendor`, nested `buyer`, `line_items`, and `taxes`; the model returned varying flat aliases such as `Supplier Name`, `supplier_name`, `items`, and `total_payable`.
- **Three-shot:** 59/64 invoices were exact. Five schema failures were due-date/vendor-shape errors detailed below.
- **LoRA:** 64/64 invoices were exact and schema-valid in this subset. This is promising but not enough to establish a full-test-set result.

The main baseline failure was output-contract drift: the zero-shot model understood many invoice values but organized them under invented flat keys. That makes strict schema validation valuable. The remaining three-shot errors were concentrated on optional due-date normalization and one vendor alias.

## Thirty representative zero-shot failures

Each row is a separate failure case. The common category is that the JSON was parseable but its keys or nesting did not conform to schema v1. Layouts 01–12 are IID; 13–16 are held out.

| Example ID | Layout | Failure category |
|---|---|---|
| TEST_IID-000012 | layout_01 | Flat/alternate keys; schema v1 mismatch |
| TEST_IID-000216 | layout_01 | Flat/alternate keys; schema v1 mismatch |
| TEST_IID-000061 | layout_02 | Flat/alternate keys; schema v1 mismatch |
| TEST_IID-000121 | layout_02 | Flat/alternate keys; schema v1 mismatch |
| TEST_IID-000062 | layout_03 | Flat/alternate keys; schema v1 mismatch |
| TEST_IID-000074 | layout_03 | Flat/alternate keys; schema v1 mismatch |
| TEST_IID-000099 | layout_04 | Flat/alternate keys; schema v1 mismatch |
| TEST_IID-000052 | layout_05 | Flat/alternate keys; schema v1 mismatch |
| TEST_IID-000125 | layout_06 | Flat/alternate keys; schema v1 mismatch |
| TEST_IID-000018 | layout_07 | Flat/alternate keys; schema v1 mismatch |
| TEST_IID-000103 | layout_08 | Flat/alternate keys; schema v1 mismatch |
| TEST_IID-000020 | layout_09 | Flat/alternate keys; schema v1 mismatch |
| TEST_IID-000237 | layout_10 | Flat/alternate keys; schema v1 mismatch |
| TEST_IID-000082 | layout_11 | Flat/alternate keys; schema v1 mismatch |
| TEST_IID-000095 | layout_12 | Flat/alternate keys; schema v1 mismatch |
| TEST_OOD-000000 | layout_13 | Flat/alternate keys; schema v1 mismatch |
| TEST_OOD-000020 | layout_13 | Flat/alternate keys; schema v1 mismatch |
| TEST_OOD-000076 | layout_13 | Flat/alternate keys; schema v1 mismatch |
| TEST_OOD-000096 | layout_13 | Flat/alternate keys; schema v1 mismatch |
| TEST_OOD-000057 | layout_14 | Flat/alternate keys; schema v1 mismatch |
| TEST_OOD-000085 | layout_14 | Flat/alternate keys; schema v1 mismatch |
| TEST_OOD-000129 | layout_14 | Flat/alternate keys; schema v1 mismatch |
| TEST_OOD-000165 | layout_14 | Flat/alternate keys; schema v1 mismatch |
| TEST_OOD-000010 | layout_15 | Flat/alternate keys; schema v1 mismatch |
| TEST_OOD-000018 | layout_15 | Flat/alternate keys; schema v1 mismatch |
| TEST_OOD-000022 | layout_15 | Flat/alternate keys; schema v1 mismatch |
| TEST_OOD-000034 | layout_15 | Flat/alternate keys; schema v1 mismatch |
| TEST_OOD-000019 | layout_16 | Flat/alternate keys; schema v1 mismatch |
| TEST_OOD-000027 | layout_16 | Flat/alternate keys; schema v1 mismatch |
| TEST_OOD-000175 | layout_16 | Flat/alternate keys; schema v1 mismatch |

## Remaining three-shot errors

| Example ID | Split / layout | Expected | Prediction issue |
|---|---|---|---|
| TEST_IID-000125 | IID / layout_06 | `due_date: 2024-06-07` | Omitted `due_date`; added `settlement_date` |
| TEST_IID-000143 | IID / layout_12 | `due_date: null` | Omitted `due_date` |
| TEST_OOD-000118 | OOD / layout_15 | `due_date: null` | Omitted `due_date` |
| TEST_OOD-000251 | OOD / layout_16 | `due_date: null`, `vendor` object | Omitted `due_date`; returned `supplier` instead of `vendor` |
| TEST_OOD-000010 | OOD / layout_15 | `due_date: null` | Omitted `due_date` |

## Next experiment

Keep this test set frozen. The next change should be made using training/validation data only: strengthen supervision that every schema key must be present, including explicit `null` for absent due dates, and avoid teaching layout-specific flat aliases as output keys. Then compare a new adapter against this same held-out set. The 32-case pilot is diagnostic; run the complete 300-per-split benchmark before making a broad performance claim.
