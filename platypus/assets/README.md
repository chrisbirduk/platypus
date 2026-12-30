# Benchmark Data Assets & Third-Party Attribution

## `redocred_bench.b85`
Base85-encoded zlib-compressed JSON excerpt of Wikipedia paragraphs and gold entity/relation annotations derived from **Re-DocRED** (Tan et al., *Re-DocRED: Addressing Incomplete Annotation in Document-Level Relation Extraction*, EMNLP 2022; built on DocRED, Yao et al., ACL 2019).
Loaded lazily by `platypus/inference/probes.py` when `inf_bench='embedded'`.

## `MQuAKE-CF-3k-v2.json` (repository root)
Counterfactual multi-hop knowledge-editing benchmark dataset from **MQuAKE** (Zhong et al., *MQuAKE: Assessing Knowledge Editing in Language Models via Multi-Hop Questions*, EMNLP 2023, https://github.com/princeton-nlp/MQuAKE).
Used by `platypus/inference/mquake.py` when `inf_mquake > 0`.
