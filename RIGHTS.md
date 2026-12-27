# Data sources and software notices

## Scope of this local version

This directory contains the study code, numeric data assignments, anonymous grades, compressed model outcomes and statistical summaries.
It omits stimulus photographs, image crops, overlays, pixel masks, raw EEG, image feature arrays, pretrained checkpoints and participant model weights.
The repository contains no manuscript or plotting assets.

The authors have not assigned a blanket public licence to their own contributions in this local version. The upstream notices below remain applicable.
A separate decision on the terms for original code and numerical results is needed before public distribution.

## Recordings and pictures

- [THINGS-EEG2](https://doi.org/10.17605/OSF.IO/3JK45) and its [raw data component](https://osf.io/crxs4/) identify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The recording data were re-epoched, normalised and averaged. Only derived outcomes and numeric event assignments are included here. Please credit [Gifford et al. (2022)](https://doi.org/10.1016/j.neuroimage.2022.119754).
- The [image component](https://osf.io/y63gw/) has a [specific licence file](https://osf.io/download/3765v/). It reserves the individual owners' rights in the photographs. See also the [THINGS licence](https://osf.io/download/52wrx/) and [Hebart et al. (2019)](https://doi.org/10.1371/journal.pone.0223792). A general licence on a repository does not cover rights its depositor lacks.
- Get study photographs through the original research data provider. Do not use the public-domain example images from [THINGSplus](https://doi.org/10.3758/s13428-023-02110-8) as experimental replacements. The stimulus identities must match.
- The image licences do not specifically grant redistribution of these study-generated masks, regional histograms or CLIP embeddings. Access to these files is separate. The current distribution records their hashes and the resulting measurements. Digital fingerprints cannot reconstruct the original mask pixels.

## Implementation sources

- The EEG modules adapt the historical [ATM-E implementation](https://github.com/ncclab-sustech/EEG_Image_decode/blob/c892f7033f84cbc24e2808a23eaedf13320a48ee/Retrieval/ATME_retrieval.py). The [MIT licence at that revision](https://github.com/ncclab-sustech/EEG_Image_decode/blob/c892f7033f84cbc24e2808a23eaedf13320a48ee/LICENSE) is included verbatim apart from line endings in [third_party/ATM-LICENSE.txt](third_party/ATM-LICENSE.txt). This attribution refers to that version only. The source file had the same SHA-256 after LF normalisation as the historical reference used in development, `2028a944dbdc17176ef14fae43a29b10020809e4ac54fee729d35693f401aef2`.
- Image helpers use the APIs of [Segment Anything](https://github.com/facebookresearch/segment-anything#license) and [OpenCLIP](https://github.com/mlfoundations/open_clip) with separately obtained checkpoints. See the [LAION model card](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K). The alternative masks in the segmentation analysis were generated separately using [Grounded-SAM](https://github.com/IDEA-Research/Grounded-Segment-Anything). These packages and their weights are not vendored.
- The paper reports analyses of public recordings. The code in the separate [Gifford encoding repository](https://github.com/gifale95/eeg_encoding/blob/main/LICENSE.md) is not included in this distribution.
