# Third-party notices

Korat’s own integration code is available under [Apache-2.0](LICENSE). Third-party
code and data retain their respective licenses. References to models describe
compatibility. Model weights are distributed separately by their respective providers.

The following excerpts from the [Korat notices](https://github.com/korat-org/Korat/blob/main/THIRD-PARTY-NOTICES.md)
include shared code and context about other parts of the service. Source paths
are relative to that project. Its [third-party licenses](https://github.com/korat-org/Korat/blob/main/THIRD-PARTY-LICENSES.md)
cover dependencies of the wider project.

## ggml quantisation tables — MIT

**In:** `engine/src/core/ggml_tables.inc` (grids, sign patterns and code books of the GGUF quantisation types, verbatim from
`ggml/src/ggml-common.h` of [llama.cpp](https://github.com/ggml-org/llama.cpp)) and the unpacking of these types in `engine/src/core/gguf.cpp` (after `ggml/src/ggml-quants.c`), compiled into `korat-engine` and the kernel libraries; `backend/src/nemochonk.jinja` and `plugins/official/language-models/src/nemochonk.jinja` (the chat template of
NemoChonk, verbatim from its `models/templates/mistralai-NemoChonk.jinja`) and the rules by which a GGUF file's vocabulary cuts a text and ends a reply (`backend/src/gguf_lm.rs`, `plugins/official/language-models/src/vocab.rs`, after `src/llama-vocab.cpp`),
compiled into `korat-serve`.

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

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
```

---

## Tokenizers — Apache-2.0

**In:** the service packages' `data/`, each from a repository under Apache-2.0:

- `qwen3vl_tokenizer.json`: the tokenizer of [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (`tokenizer.json`), which Qwen3-VL and Qwen-Image work with too,
  Copyright 2024 Alibaba Cloud, unmodified.
- `qwen35_tokenizer.json`: the Qwen3.5 tokenizer (Copyright 2026 Alibaba Cloud) as published with MOSS-Image (Copyright the OpenMOSS authors), from
  [unsloth/MOSS-Image-SFT-FP8](https://huggingface.co/unsloth/MOSS-Image-SFT-FP8) (`tokenizer/tokenizer.json`), unmodified.
- `t5_tokenizer.json`: the vocabulary of Google's [T5](https://huggingface.co/google-t5/t5-base), from [Flex.1-alpha](https://huggingface.co/ostris/Flex.1-alpha)
  (`tokenizer_2/tokenizer.json`), Copyright 2025 Ostris, LLC. Changed: `prepend_scheme` of its pre-tokenizer is "first" instead of "always", and the file is written without spaces and line breaks.
- `muse_tokenizer.json`: the tokenizer of [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`tokenizer.json`), Meta, unmodified. Its chat template
  (`chat_template.jinja` there, `backend/src/muse.jinja` and `plugins/official/language-models/src/muse.jinja` here) is compiled into `korat-serve` and into the plugin of the language models.

The Apache-2.0 text is in [`THIRD-PARTY-LICENSES.md`](https://github.com/korat-org/Korat/blob/main/THIRD-PARTY-LICENSES.md).

## Guesses of a language model, pictures and objects — MIT, Apache-2.0

- `engine/src/llm/dflash.*` is transcribed from [DFlash](https://github.com/z-lab/dflash), Copyright (c) 2026 Z Lab, MIT.
- How pictures and videos are made ready for Qwen's models (`backend/src/{sight,h3}.rs`), and the networks of SAM 3 with what follows an object through a clip (`engine/src/models/sam3*`), are written anew after [Transformers](https://github.com/huggingface/transformers), copyright The Hugging Face team, for SAM 3 also
  The Meta AI Authors, Apache-2.0; pictures for NemoChonk after [mistral-common](https://github.com/mistralai/mistral-common), Copyright 2024 Mistral AI, Apache-2.0. Where SAM 3.1 differs, it behaves as Meta's own program does. No weights are included; SAM 3's have the SAM License.
- The prompts of Fish Audio Drama 3 (`backend/src/speech_fish.rs`) have the forms [SGLang-Omni](https://github.com/sgl-project/sglang-omni) writes, Copyright 2025-2026 SGLang-Omni Team, Apache-2.0. The weights, not included, have the Fish Audio Community License, which has terms of its own for commercial and hosted use.
- Tokenizers made of a model's older files (`backend/src/{bpe,tekken,spm}.rs`, `from_pieces` in `ltx.rs`) and chat templates (`template.rs`, `jinja.rs`) follow Transformers' converters (`convert_slow_tokenizer.py`) and `apply_chat_template`, rewritten in Rust.
- [VoxCPM](https://github.com/OpenBMB/VoxCPM) (`engine/src/models/voxcpm*`, `backend/src/speech_vox.rs`, `plugins/official/voxcpm`), OpenBMB, and [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (`qwen_tts*`, `speech_qwen.rs`), Alibaba Cloud, are written anew after their makers' code, Apache-2.0.

The Apache-2.0 and MIT texts are in [`THIRD-PARTY-LICENSES.md`](https://github.com/korat-org/Korat/blob/main/THIRD-PARTY-LICENSES.md).

## Rust dependencies

The locked WebAssembly build includes the following dependency tree, including build tools. Where Apache-2.0 is one of several alternatives, this distribution uses that option. The [Apache license](LICENSE) is included at the repository root. Additional terms and notices follow.

| Crate | Version | Upstream license |
|---|---|---|
| itoa | 1.0.19 | MIT OR Apache-2.0 |
| memchr | 2.8.4 | Unlicense OR MIT |
| proc-macro2 | 1.0.113 | MIT OR Apache-2.0 |
| quote | 1.0.47 | MIT OR Apache-2.0 |
| serde | 1.0.230 | MIT OR Apache-2.0 |
| serde_core | 1.0.230 | MIT OR Apache-2.0 |
| serde_derive | 1.0.230 | MIT OR Apache-2.0 |
| serde_json | 1.0.158 | MIT OR Apache-2.0 |
| syn | 3.0.14 | MIT OR Apache-2.0 |
| unicode-ident | 1.0.27 | (MIT OR Apache-2.0) AND Unicode-3.0 |
| zmij | 1.0.23 | MIT |

### memchr 2.8.4 LICENSE-MIT

````text
The MIT License (MIT)

Copyright (c) 2015 Andrew Gallant

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
````

### unicode-ident 1.0.27 LICENSE-UNICODE

````text
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2023 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
````

### zmij 1.0.23 LICENSE-MIT

````text
Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
````
