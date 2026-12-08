# Third-party software and models

Nothing in this table is redistributed by this repository except the vLLM-derived source files named in `NOTICE`.

| Component | Licence | How it is used | Redistributed here |
|---|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) @ `16d57e9e` | Apache-2.0 | serving engine; the patches in `patches/` apply to it; the Octave reference and kernels were ported from it | ported/derived files only (see `NOTICE`) |
| [MKRWW/Qwen4-35B-A3B-int4-AutoRound](https://huggingface.co/MKRWW/Qwen4-35B-A3B-int4-AutoRound) @ `388cfc7` | apache-2.0 (model card) | target model of all measurements | no (download with `scripts/download_model.sh`) |
| [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) @ `162f0a55` | Apache-2.0 since revision `162f0a55` (model card + `LICENSE` in the repository) | DFlash2 drafter in the speculative-decoding measurements | no — neither the weights nor any converted (e.g. 4-bit) copy |
| PG-19 test split ([google-deepmind/pg19](https://github.com/google-deepmind/pg19)) | Apache-2.0; texts public domain (Project Gutenberg) | NLL documents of the quality protocol | no |
| GSM8K ([openai/grade-school-math](https://github.com/openai/grade-school-math)) | MIT | quality protocol (vLLM's `gsm8k_eval.py`) | no |

## About the DFlash2 drafter

The drafter is licensed under Apache-2.0 since revision `162f0a55` (the measurements used the earlier revision
`cb9d9b2`, whose `model.safetensors` has the same SHA-256 as `162f0a55`). Download it from the original repository:
`scripts/download_hf.sh` + `scripts/drafter_files.tsv` fetch that revision and check the weights' SHA-256.
`scripts/p6_drafter_w4_quant.py` converts the downloaded drafter to 4-bit weights; this repository ships neither the
weights nor a converted copy.
