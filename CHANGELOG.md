# Changelog

This file follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `graphsentinel demo` walks the whole path over synthetic operations: it learns, calibrates, releases a model, opens it again, scores, explains the strongest alert and derives the risk of its accounts.
- `graphsentinel doctor` says what is installed, what the machine has, where the data are and what is missing.
- Contracts for two kinds of data, operations between accounts and transactions that spend from others, with one rule for what each decision may see.
- Two detectors made of decision trees, `event_boosting` and `transaction_boosting`.
- `graphsentinel experiments run` trains, scores and judges what a TOML file asks. It gives metrics that never count an unknown class, calibration, costs, intervals that join blocks and seeds, and paired comparisons corrected by family. An interrupted experiment goes on where it was, and two that need the same training share it.
- `graphsentinel experiments lock`, and a test period that is opened once.
- `graphsentinel report` writes the tables and figures of the documents from `results/`. With `--check` it fails if somebody has edited one by hand.
- Five controls, among them shuffled classes and edges, and seven ways to see where a model fails.
- Tests that every detector, data set and command passes as soon as its file exists.
- Released models that name the SHA-256 of every file, and do not open if anything changed.
- Exact occlusion of earlier operations, counterfactuals, and the risk of an account, a relation and a group.
- An image with neither privileges nor a shell. Compose runs its demonstration on a read-only disk and without network.
- Continuous integration with tests, types, security, licenses and the image; releases from a tag; weekly updates.
