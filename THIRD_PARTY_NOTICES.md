# Third-party notices

The project includes the following third-party material. Each upstream licence applies to the code identified below.

| Path or material | Source | Licence | Notice |
| --- | --- | --- | --- |
| `workers/separation/vendor/msst/` | ZFTurbo/Music-Source-Separation-Training, Copyright (c) 2024 Roman Solovyev (ZFTurbo). Sources derive from upstream commit `2ba884c2083070c4061fb2d5e3afc41e32420b8a` except `utils/settings.py` (an earlier upstream revision, before the multi-resolution bleed metrics) and `inference.py`, modified by the project to load a model once and reuse it (`load_model`, `proc_folder(..., loaded=)`) | MIT | `workers/separation/vendor/msst/LICENSE` |
| MSST model definitions fetched locally | `workers/separation/scripts/fetch_vendor.py` identifies the exact upstream commit and verifies the Git blob IDs. The model definitions are installed separately under their upstream terms. | Upstream terms | Upstream source |
| `workers/separation/vendor/sfc_locoformer/` | spectral_feature_compression (SFC-Locoformer), recorded source revision `bf61e1e`, Copyright (c) 2026 National Institute of Advanced Industrial Science and Technology (AIST), Japan | MIT | `workers/separation/vendor/sfc_locoformer/LICENSE` |
| `workers/separation/vendor/sfc_locoformer/spectral_feature_compression/core/model/bandit_split.py` | Band-split classes derived from BandIt (Karn Watcharasupat) | MIT | BandIt notice below |
| `workers/separation/vendor/sfc_locoformer/spectral_feature_compression/core/model/bslocoformer.py` | Also Copyright (c) 2024 Mitsubishi Electric Research Laboratories (MERL), from merlresearch/tf-locoformer | Apache-2.0 (the file header carries both identifiers) | Apache-2.0 text: `workers/separation/vendor/sam_audio/LICENSE-DACVAE` |
| `workers/separation/vendor/sam_audio/sam_audio/` | facebookresearch/sam-audio at `bb4c6999d2677c7402360e426afc01ddfad6dce0`, Meta Platforms, Inc. | SAM License | `workers/separation/vendor/sam_audio/LICENSE-SAM` |
| `workers/separation/vendor/sam_audio/sam_audio/model/patcher.py` | Contains padding and convolution helpers from facebookresearch/audiocraft, Copyright (c) Meta Platforms, Inc. and affiliates | MIT | notice below |
| `workers/separation/vendor/sam_audio/sam_audio/model/transformer.py` | Timestep embedding after openai/glide-text2im, Copyright (c) 2021 OpenAI | MIT | notice below |
| `workers/separation/vendor/sam_audio/dacvae/` | facebookresearch/dacvae at `414c20785fc3a28373073ea8ef7a1316eeeaca6e`, Meta Platforms, Inc. | Apache-2.0 | `workers/separation/vendor/sam_audio/LICENSE-DACVAE` |
| `workers/separation/vendor/sam_audio/dacvae/nn/quantize.py` | Vector quantisation after karpathy/deep-vector-quantization, Copyright (c) 2021 Andrej Karpathy | MIT | notice below |
| `workers/separation/an_separation/audioset.py` | The 527 AudioSet class names in the output order of PANNs CNN14 (`class_labels_indices.csv` of qiuqiangkong/audioset_tagging_cnn, Copyright (c) 2018-2020 Qiuqiang Kong, MIT); the class names come from the AudioSet ontology (Google Inc.) | MIT for the list order; CC BY-SA 4.0 for the ontology names. This file is offered under CC BY-SA 4.0 |
| `workers/separation/an_separation/event_tagging.py` | PANNs Cnn14 in qiuqiangkong/audioset_tagging_cnn and panns_inference, Copyright (c) 2018-2020 Qiuqiang Kong | MIT (notice below) |
| `workers/separation/an_separation/pe_frame.py` | facebookresearch/perception_models (`core/audio_visual_encoder`), ModernBERT and DAC as implemented in huggingface/transformers; byte-level BPE with the GPT-2 splitting rule (openai/gpt-2, Software Copyright (c) 2019 OpenAI, Modified MIT) | Apache-2.0; Modified MIT |
| `workers/separation/an_separation/sam_audio.py` | facebookresearch/sam-audio (`SAMAudio` input alignment, anchors, time embedding, ODE) | SAM License (`workers/separation/vendor/sam_audio/LICENSE-SAM`) |
| `workers/separation/an_separation/t5_text.py` | `T5EncoderModel` and the Unigram tokenizer in huggingface/transformers and tokenizers, Copyright 2018- The Hugging Face team | Apache-2.0 |
| `workers/separation/an_separation/translate.py` | `MarianTokenizer`, `MarianMTModel` and beam search in huggingface/transformers 4.57; SentencePiece `nmt_nfkc` normalisation (google/sentencepiece) | Apache-2.0 |
| `workers/separation/an_separation/xling.py` | `BertModel` in huggingface/transformers, BertWordPiece and Unigram in huggingface/tokenizers, Pooling/Dense/Normalize in sentence-transformers | Apache-2.0 |
| `workers/separation/an_separation/sfc_analysis.py` | Inference procedure and model configuration of spectral_feature_compression (AIST) | MIT (`workers/separation/vendor/sfc_locoformer/LICENSE`) |

SAM Audio is subject to the SAM License in the vendor directory. Model weights are downloaded separately for local use. The worker's model catalogue records the source, revision and licence for each asset.

## MIT notice

The MIT-licensed material named above (Qiuqiang Kong; Meta Platforms, Inc. and affiliates; OpenAI; Andrej Karpathy) is used under these terms:

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## BandIt notice

MIT License

Copyright (c) 2024 Karn Watcharasupat

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
