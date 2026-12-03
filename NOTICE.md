# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the project this tool ports, a verbatim copy of `third_party/BALM-LICENSE-MIT.txt` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| BALM (meyresearch/BALM @ 01b8e8d4) | MIT | https://github.com/meyresearch/BALM | vendored; licence text in `third_party/BALM-LICENSE-MIT.txt` |
| ESM-2 150M (biohub/esm2_t30_150M_UR50D @ a695f604, formerly facebook/) | MIT (Hugging Face licence tag) | https://huggingface.co/biohub/esm2_t30_150M_UR50D | weights; not stored in this repository |
| BALM checkpoint (BALM/bdb-cleaned-r-esm-lokr-chemberta-loha-cosinemse @ 3909a3f4) | MIT, assumed. Assumed the same as the tool's code (Kyle's rule, 2026-12-03: where no weights licence is stated, use the code's). Checked 2026-12-03: the model card has no licence field or text; the BALM README's Licence section points to LICENSE.md (MIT) and links these models as the project's pretrained models | https://huggingface.co/BALM | weights; not stored in this repository. Confirm with the authors if this goes public. |
| ChemBERTa-77M-MTR (DeepChem @ 66b895ca) | MIT, assumed. Assumed the same as the tool's code (Kyle's rule, 2026-12-03: where no weights licence is stated, use the code's). Checked 2026-12-03: the model card has no licence field or text; DeepChem's code repository is MIT | https://huggingface.co/DeepChem/ChemBERTa-77M-MTR | weights; not stored in this repository. |
