# Sources

- `protocol/common.py`, `evaluate.py`, `pass_rates.py`: unchanged course files from https://github.com/CUHKSZ-Course/DDA5001-26Fall/tree/e99c89ddb7f4f762b5f9f7243afccaf0061f95e4/p2 . Hashes are checked by b6core.py.
- External training panel: same public course 160-question screened teacher demonstration panel. Preserve course attribution and `data/MATH-LICENSE`.
- Extra MATH training questions: EleutherAI/hendrycks_math revision21a5633873b6a120296cce3e2df9d5550074f4a3; MATH authors Hendrycks et al. Data license supplied in data/MATH-LICENSE.
- MATH-500: HuggingFaceH4/MATH-500 revision6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be.
- GSM8K: OpenAI, https://github.com/openai/grade-school-math (MIT), mirrored in openai/gsm8k revision740312add88f781978c0658806c59bc2815b9866. See data/GSM8K-LICENSE.
- DFT: Wu et al., arXiv2508.05629. The new study variant is a detached mean-preserving mixture, not a claim of first inventing confidence reweighting or a weight floor.
- Library dependencies retain their own licenses; environments/base weights are not bundled.
