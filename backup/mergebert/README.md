# MergeBERT: Reproduction Implementation and Baseline Results for Peer Review

This public package contains sanitized source code, aggregate results, and rerun instructions. Full datasets, features, per-record predictions, and model weights are not uploaded.

| Current cloud result | Matches | Evaluated | Missing predictions counted as failures | Full test set | Micro-average EM | Macro-average EM |
|---|---:|---:|---:|---:|---:|---:|
| Author-confirmed run | 549 | 1591 | 72 | 1663 | 33.01% | 33.43% |

See [RESULTS.md](RESULTS.md) for per-repository results and the evaluation denominator, and [REVIEW_RESPONSE_ZH.md](REVIEW_RESPONSE_ZH.md) for the Chinese reviewer response. The cloud run used scripts uploaded from the local environment. GPU constraints required two executions; these were not independent experiments with different random seeds.

This public package reports only the current cloud aggregate and does not include earlier local experimental results. The commands below explain how to rerun the public adaptation; they do not replace private cloud execution records. See [PROTOCOL.md](PROTOCOL.md) for implementation differences.

## Public Contents

- `colab_reference/mergebert.ipynb`: Reference notebook with outputs, execution counts, and additional metadata removed.
- `colab_reference/cell_*.py`: Source code for the reference cells, preserving the model definition and core alignment and inference logic.
- `colab_reference/scripts/`: Scripts for cached preprocessing, nine-class labeling of all records, training, full-set evaluation, verification, and data import.
- `reports/cloud_confirmed_1663_20261114/`: Current cloud aggregates, without per-sample data.
- `examples/synthetic_raw.json`: A hand-written synthetic format example that is not taken from the experimental data.

## Environment

Use Python 3.11, Git 2.45.2 (including `merge-file --diff-algorithm=histogram`), and a CUDA-enabled PyTorch installation. The original experiment used PyTorch 2.6.0+cu124, a batch size of 8, AMP, and gradient checkpointing. After installing a PyTorch build suitable for your machine, install the remaining dependencies from `requirements.txt`. This package does not require an external LLM service or API key.

Run the following commands from `backup/mergebert/`:

```bash
python -m pip install -r requirements.txt
python colab_reference/scripts/download_model.py
```

The download is the public `huggingface/CodeBERTa-small-v1` pretrained encoder, not a locally trained model. The script verifies the content hashes of five files. If you already have the same encoder, set `MERGEBERT_MODEL_PATH` to use it without downloading it again. Set `MERGEBERT_GIT` if Git is not on your PATH.

## Importing Private Data and Rerunning

The synthetic example illustrates the input format: a JSON array whose records contain `uid`, `repository`, and `raw`. The `raw` object must contain the strings `a_contents`, `b_contents`, `o_contents`, and `res_region`; `res_label` is optional. The importer does not drop samples or automatically deduplicate them. UIDs must be unique within each subset.

```bash
python colab_reference/scripts/import_data.py --split sort_by_prerepo --train /path/to/prerepo_train.json --test /path/to/prerepo_test.json
python colab_reference/scripts/prepare_all.py --split sort_by_prerepo
python colab_reference/scripts/run_colab.py --split sort_by_prerepo
```

Use your existing, correctly partitioned dataset; do not treat the synthetic example as experimental data. The importer does not infer a new chronological split. See PROTOCOL.md for the temporal protocol and dataset counts. The original experimental data are required to verify the reported values; this PR does not claim that the public example alone can reproduce the accuracy in the table.

By default, outputs are written to `runtime/colab_reproduction_sort_by_prerepo`, with shared caches in `runtime/shared/`. Set `MERGEBERT_RUN_ROOT` to specify a separate run directory. Use an empty run directory for a new experiment: the runner skips existing models or metrics to avoid accidental overwrites.

Each run saves formatted training and test data, per-record label audits, the trained model, and per-record predictions. Test data also undergo tokenization and merge preprocessing, but no supervised classification labels are generated; reference answers are used only for final scoring. `verify_final.py` recomputes full-set counts and EM and verifies the final model hash.

## Pre-publication Checks

```bash
python -m unittest discover -s tests -v
```

See [PRIVACY.md](PRIVACY.md) for the public disclosure boundary and scanning notes. The complete private experiment is not included as an attachment to this PR.
