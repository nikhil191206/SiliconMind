# Labeled constraint set (E7)

Hand-authored natural-language edit requests with the constraint a correct parser should return.
Used to measure `modules/llm_interaction/constraint_parser.py` (precision/recall, clarification trigger, calibration)
with `experiments/eval_constraint_parser.py`. The files are small and are committed on purpose
(`.gitignore` only excludes `data/raw/*` and `data/processed/*`).

| file | rows | purpose |
|---|---|---|
| `constraint_pairs_dev.jsonl` | 40 | prompt, model and parser iteration |
| `constraint_pairs_test.jsonl` | 100 | final measurement only (sachi.md S2.1) |

## Test set freeze

- The test set was authored first, before any parser measurement, and is frozen.
- SHA-256 of `constraint_pairs_test.jsonl`: `0a1ccdf7306bc07189b98b6c514576101f0a9d7c5dd5897580869f122121ea3c` (also in `constraint_pairs_test.sha256`).
- `tests/unit/llm_interaction/test_labeled_set_schema.py` fails if the file no longer matches that hash.
- `experiments/eval_constraint_parser.py --split test` refuses to run unless `--final` is given, the git tag
  `llm-freeze-v1` exists, and the hash matches. Do not read or run the test set while iterating on prompts or models.
- If the test set has to change, that is a deliberate act: record the old hash here, the new hash, the reason and the date.

## Row format

```json
{"id": "dev-001", "design": "ibm01", "request": "Move node 4021 away from node 87.",
 "context": {"node_ids": [4021, 87], "placement_ref": "dreamplace_seed0"},
 "expected": {"constraint_type": "MOVE_AWAY_FROM", "affected_node_ids": [4021],
              "reference": {"type": "NODE", "value": 87}, "strength": "SOFT", "requires_clarification": false},
 "notes": ""}
```

- `design`: a real design from `config/shared_config.yaml` (`dataset_split`) or `ariane`. No invented chips.
- `context.node_ids`: every node id written in the request, valid or not (a net id used as an EDGE reference is not listed).
- `context.placement_ref`: the placement source name. The harness loads
  `data/processed/placements/<design>/<placement_ref>.json` (parent.md section 4.9) when it exists. If it does not, it uses
  a deterministic grid placement of the real graph and writes `"placement_source": "grid_stand_in"` in the result, so the
  run is labelled. Pass `--require-real-placement` to forbid the stand-in.
- `expected` for UNCLEAR rows: `affected_node_ids: []`, `reference: null`, `strength: null`, `requires_clarification: true`.
  Reference and strength are not scored on those rows.
- A REGION reference is a box in **die fractions** (0..1, origin bottom-left as in DEF, so "top" means large y), with
  `"units": "die_fraction"`. The harness converts a predicted absolute box to fractions with the design's die size and counts
  it correct at IoU >= 0.5.

## Vocabulary (decided, and the limits of it)

Real ISPD nodes have no semantic names; only the integer `node_id` exists, and Ariane's names are lost in `CircuitGraph`.
So requests refer to nodes **by id only**, written as `node 12`, `node_12`, `macro 7`, `cell 205`, bare `7`, or `o4021`
(the name `modules/evaluation/def_io.py` gives a node in DEF export), and to places by **die geometry** (corners, edges, halves, center).
Name-based references and size/rank references ("the largest macro", "the cell nearest the centre") are out of scope, because a
correct label would depend on a placement this repository does not commit. Adding them needs either a node-name map in
`CircuitGraph` (a schema change, ask first) or labels computed from the real placement at evaluation time.

## Label conventions

Region boxes (die fractions): corner = 0.25 x 0.25 box in that corner; edge = band 0.10 wide along that side; center = 0.35..0.65 on both
axes; half = 0.5 of the die. The grounded prompt (v1) states the same conventions.

| constraint_type | used for | wording examples |
|---|---|---|
| MOVE_AWAY_FROM | increase distance from a node, net or region | "away from", "farther from", "push away" |
| MOVE_TOWARD | decrease distance to a node, net or region | "closer to", "toward", "bring nearer" |
| FORBID_ADJACENT | prohibit abutting a node | "next to", "touching", "adjacent", "neighbors" |
| FORBID_REGION | exclude a region | "keep out of", "must not be in", "avoid" a region |
| PREFER_REGION | require or favour a final region | "place in", "should be in", "move into", "belongs on" |
| UNCLEAR | ask the user instead of editing | see below |

- The first-mentioned node is the one moved (affected). The node it is measured against is the reference and stays frozen.
- "move toward the middle" is MOVE_TOWARD with a REGION reference; "put it in the center" is PREFER_REGION.
- Strength is HARD only for explicit obligation language (must, never, strictly, absolutely, at all costs, forbidden, "hard rule",
  "under any circumstances"); everything else, including "should", "please", "don't" on its own, is SOFT.
- UNCLEAR rows (28 % of the test set, 27.5 % of dev) cover: no identifiable target, a target without direction or reference,
  contradictions, requests that are not placement edits or are questions, a node id outside the design, a self-reference, and
  vague quantifiers or pronouns. A node id outside the design must be UNCLEAR, never a guess.
- Id bounds used when authoring: ibm01 valid ids are below 12,000 and invalid ones above 100,000; ibm02 valid below 19,000;
  ariane valid below 133 and invalid from 200. Net ids used as EDGE references are below 13,000 (ibm01) and 19,000 (ibm02).
  `experiments/eval_constraint_parser.py --validate-against-cache` checks every id against the real graphs in `data/processed/`
  once they are built, which this repository's CI cannot do.

## Not covered by this set

Requests naming a design object by size or rank, multi-reference requests ("away from nodes 9 and 10", the schema holds one
reference), and non-English requests.
