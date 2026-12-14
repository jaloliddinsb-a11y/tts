---
title: Datasheet template
description: Datasheets for Datasets (Gebru et al.) template - required for every dataset MultiVoice uses.
---

# Datasheet template

Every dataset used by MultiVoice ships a datasheet following
*Datasheets for Datasets* (Gebru et al., 2021). Copy this template to
`docs/data/datasheet-<name>.md`, answer every question, and link it
from the dataset's row in [sources](sources.md). A dataset without a
completed datasheet is not used.

Answer concretely; where something is unknown, write what is unknown
and who will check it. Do not leave questions unanswered.

## Motivation

- For what purpose was the dataset created? Was there a specific task
  or gap it was meant to fill?
- Who created the dataset (which team, institution, or community), and
  on behalf of whom?
- Who funded the creation, if applicable?
- For MultiVoice: why is this dataset used (pretraining, fine-tuning,
  evaluation), and for which language(s)?

## Composition

- What do the instances represent (audio segments, transcripts,
  speaker metadata)? How many of each?
- What is the total duration in hours, **measured** (not assumed), and
  per speaker where known?
- Does the dataset contain all possible instances, or a sample? How
  was the sample selected?
- What data does each instance contain? Is there a label or target
  (transcript, speaker ID)? How were labels produced?
- Is any information missing, noisy, or inconsistent? Quantify if
  known.
- Does the dataset contain confidential or personal data (voices are
  biometric data)? What consent covers it?
- Are there social biases in speaker coverage (gender, dialect, age,
  region)? What is known and unknown?
- Does the dataset contain text or audio that could be offensive or
  harmful if misused?

## Collection process

- How was the data collected (crowdsourcing, studio recording, web
  crawl, derived from another dataset)?
- Who collected it? Were collectors compensated?
- Over what timeframe?
- Was an ethics review performed?
- **Consent**: what release forms or consent terms cover the voices?
  Do they allow the intended release license and commercial use? When
  were they signed (before recording is required)?
- For derived datasets: what are the upstream licenses, and do they
  permit this use?

## Preprocessing, cleaning, labeling

- What preprocessing was applied (VAD segmentation, resampling,
  normalization)?
- What ASR re-transcription and forced alignment were used (models and
  versions)? Note: cleaning ASR must differ from evaluation ASR.
- What filters were applied (CER threshold, quality scores, speaker
  clustering)? What fraction was dropped?
- Is the raw data retained, and where?
- Is the software used available (link to the pipeline code)?

## Uses

- What tasks has the dataset been used for in this project?
- Is there anything about the composition or collection that limits
  future uses (for example, read speech only, single dialect)?
- What uses are prohibited by the license or consent terms?
- Is the dataset used for evaluation? If so, how is train/test
  separation guaranteed?

## Distribution

- How is the dataset distributed (WebDataset shards, Hub repo, internal
  storage)? Under what license?
- When was or will it be released? Is it gated?
- Have any third parties imposed restrictions on redistribution?
- Are export controls or other regulations relevant?

## Maintenance

- Who maintains the dataset (name or role, contact via the repository)?
- How can users report errors or request removal of their data?
- Will the dataset be updated? How are versions tracked?
- If others want to contribute, what is the process
  ([CONTRIBUTING.md](https://github.com/jaloliddinsb-a11y/tts/blob/main/CONTRIBUTING.md))?
- What is the retention and deletion policy for personal data
  (revocation requests)?
