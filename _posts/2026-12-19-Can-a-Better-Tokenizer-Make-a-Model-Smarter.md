---
layout: post
title: "Can a Better Tokenizer Make a Model Smarter? Extending Gemma-3 for Indian Languages"
categories: llm tokenizers indic
date: 2026-12-19 11:00:00 +0530
author: Akash Singh
description: >
  Part two of two. I added 16k Indian-language tokens to Gemma-3 1B and trained
  it on one M5 Pro, from embedding-only training to a 100M-token LoRA run. The
  smaller, extended vocabulary made five languages an estimated 1.6× faster on average, Odia 2.4×; training made
  them better than the original, and on speech transcripts from a source it had
  trained on, better than Sarvam-1 at 2.5× the size. It did not move the Indic
  reasoning benchmarks I ran. And
  one packing bug took 33 points off ARC-Easy without touching any
  bits-per-byte number.
tags: [tokenizers, vocabulary-extension, LoRA, continued-pretraining, Indic, Odia, Gemma-3, Sarvam, MLX, Apple-Silicon, evaluation]
---
{% raw %}
<figure>
  <img src="/assets/images/indic-tokenizer/indic-tok-P2F1-quality-speed.png"
       alt="Scatter plot of words per second against bits per byte on five Indian languages. Gemma-3 1B is at 38 words per second and 0.787. Adding 16k tokens moves to 62 words per second but 1.175 before training. Training moves it back up at the same speed: 0.805 with embedding-only training, 0.757 with LoRA on 6M tokens, 0.683 with LoRA on 100M tokens. LoRA without new tokens reaches 0.715 at 42 words per second. Sarvam-1 is at 27 words per second and 0.599."
       style="max-width:100%;border-radius:6px;background:#0d1117;" />
  <figcaption style="text-align:center;color:#6e7681;font-size:0.85em;margin-top:6px;">
    Every model in this post on one chart: speed on the five target languages (x) against quality on them (y, higher is better). Words per second is estimated: measured decode tokens/s divided by tokens per word on FLORES. The tokenizer moves you right; training moves you up. <em>Measured.</em>
  </figcaption>
</figure>

[Part one](/llm/tokenizers/indic/2026/12/19/The-Token-Tax-Shrinking-an-LLM-Vocabulary-for-Indian-Languages.html)
ended with a result I didn't like. Adding 16,384 Indian-language tokens to
Gemma-3 cut the tokens Odia needs per word from 4.8 to 2.2, but made the model
*worse* at Odia, Gujarati, Telugu, Kannada and Punjabi, by 17–24% after an hour
of training the new rows. My working answer was that a better tokenizer gives
you speed, not intelligence.

This post tests that properly. The question has two halves that are easy to
blur: **does the model get better at these languages** (fluency, measured as
bits per byte), and **does it get better at reasoning in them** (benchmarks).
The rule from part one still holds: every change is measured against English,
seven other Indian languages and romanized text too. **Boost, don't break.**

Everything ran on one M5 Pro (64 GB) in MLX, one training run at a time,
mostly overnight.

The short version:

- **Training only the new token rows is the lowest-risk option.** The original
  weights don't change at all; English and the untouched languages move by at
  most 0.12%, through the shared output layer. Quality on the five targets improves slowly: each doubling of
  data closes about a quarter of the gap. After 24M tokens Odia is 13.5% better
  than the original and the other four are still 7–9% worse.
- **LoRA is what actually teaches.** At 6M tokens, LoRA without new tokens beats
  LoRA with them on four of five languages. The new tokens buy speed, and need
  more data to pay off on quality.
- **At 100M tokens, LoRA + new tokens beats everything else I trained:** 13%
  better than the original Gemma on the five targets (news text), **26% better
  on speech transcripts, and better than Sarvam-1 there** (0.706 vs 0.823 bits per
  byte), at an estimated **2.3× more words per second than Sarvam-1**. Pruning plus
  the new tokens make the five languages an estimated 1.6× faster than the original
  Gemma (Odia 2.4×). The speech comparison
  isn't a fair head-to-head: my training mix included transcripts from the same
  source, and most of that gain arrived when the run reached them (§9).
- **None of it moved the Indic reasoning benchmarks.** IndicCOPA and
  ARC-Challenge in the five targets stay at chance through every step. Sarvam-1
  is clearly above chance. That says these benchmarks didn't move, not that
  nothing about reasoning could have.
- **A packing bug made LoRA look like it destroyed reasoning** (ARC-Easy
  0.73 → 0.40). Bits per byte saw nothing. The fix was one flag.
- **Mixing 10% of other languages into training is enough to protect them.**
  With none, the seven Indian languages I didn't train on got 58% worse.
- **English pays a real price at 100M tokens:** ARC-Easy −12 points, PIQA −4.

### Results at a glance

| Step (Gemma-3 1B) | Tokens/word, 5 targets | Words/s, 5 targets (bf16) | bpb, 5 targets (news) | bpb, 5 targets (speech) | bpb, 7 other Indic | ARC-Easy | COPA, 5 targets |
|---|---|---|---|---|---|---|---|
| Original | 3.23 | 38 | 0.787 | 0.958 | 0.718 | 0.734 | 0.515 |
| Pruned to 160k (part one) | 3.23 | 42 | 0.787 | 0.957 | 0.719 | 0.732 | 0.515 |
| + 16k Indic tokens, untrained | **2.14** | **62** | 1.175 | 1.210 | 0.719 | — | 0.498 |
| + train new rows only, 24M tokens | 2.14 | 62 | 0.805 | 1.040 | 0.719 | 0.732 | 0.502 |
| + LoRA, 6M tokens | 2.14 | 62 | 0.757 | 0.962 | 0.702 | 0.688 | 0.511 |
| **+ LoRA, 100M tokens** | 2.14 | 62 | **0.683** | **0.706** | **0.694** | 0.612 | 0.531 |
| *LoRA, no new tokens, 6M* | 3.23 | 42 | 0.715 | 0.876 | 0.695 | — ¹ | 0.515 |
| *Sarvam-1 (2.5B)* | 2.10 | 27 | **0.599** | 0.823 | 0.748 ² | 0.794 | **0.608** |

<p style="color:#6e7681;font-size:0.85em;">bpb = bits per byte, lower is better. "5 targets" = Odia, Gujarati, Telugu, Kannada, Punjabi. Words/s is an estimate: measured MLX decode tokens/s (batch 1, M5 Pro) ÷ tokens per word on FLORES. Real output text may tokenize differently. COPA chance is 0.50. ¹ Trained before the packing fix (§5), so its ARC-Easy (0.430) understates it. ² Includes Urdu (1.52), which Sarvam-1's tokenizer barely covers.</p>

> **Prerequisites:** Part one's check suite (bits per byte, §2) and its pruned
> 160k Gemma-3 1B are the starting point. [LoRA](https://arxiv.org/abs/2106.09685)
> trains small low-rank adapters next to frozen weights; that's all you need
> to know about it here.

---

## Contents

1. [The setup](#1-the-setup)
2. [Train only the new rows](#2-train-only-the-new-rows)
3. [How to start a new token](#3-how-to-start-a-new-token)
4. [Is it the tokenizer or the training?](#4-is-it-the-tokenizer-or-the-training)
5. [The newline bug](#5-the-newline-bug)
6. [How much mixed-in data protects the rest?](#6-how-much-mixed-in-data)
7. [What the tokenizer buys: speed](#7-what-the-tokenizer-buys)
8. [Reasoning: the benchmarks that didn't move](#8-reasoning)
9. [Scaling to 100M tokens](#9-scaling-to-100m-tokens)
10. [What's still open](#10-whats-still-open)

[Appendix: reproduce it](#appendix-reproduce-it)

---

## 1. The setup

**Base.** Gemma-3 1B (pretrained, not instruction-tuned), pruned to 160k tokens
as in part one. That change is measurably free, and it makes room.

**Tokenizer.** 16,384 new tokens for Odia, Gujarati, Telugu, Kannada and Punjabi:
the five languages where Sarvam-1's tokenizer beats Gemma's by the most. They come
from continuing BPE on top of Gemma's own merges, with two constraints that matter
more than anything else in this post:

- **Merges only inside the five scripts.** A new merge can only join two pieces
  that are both pure Odia (or pure Gujarati, …).
- **Appended after every existing merge.** Existing merges always win.

Together these mean English, Hindi and the other six Indian languages encode to
**exactly the same ids as before**. I checked 5,700 FLORES sentences, plus
parity between `tokenizers` and the `AutoTokenizer` the runtime loads, since
part one taught me that one the hard way. Total vocabulary: 176,105, still 33%
smaller than the original Gemma. On FLORES, the five languages need 35% fewer
tokens (159,314 → 103,969).

**What trains.** Three options, from cheapest to most capable:

| Option | What changes | Risk to everything else |
|---|---|---|
| New rows only | the 16,384 new embedding rows; body and all old rows frozen | minimal: old rows' max change is exactly 0.0, but the new rows join the output layer |
| LoRA | rank-16 adapters on every linear layer of the frozen body | some: the body is shared by every language |
| LoRA + new rows | both | some |

**Data.** For the short runs (6M–24M tokens): Wikipedia plus IndicVoices *train*
transcripts in the five languages. One quirk I found only while checking this
post: my loader queued each language's transcripts *after* its Wikipedia text
instead of shuffling the two together. The 6M-token runs used up less than the
Wikipedia part, so they saw almost no transcripts. That doesn't affect the
comparisons below, which all use the same loader, but it matters in §9. For the 100M run: AI4Bharat's
[Sangraha](https://arxiv.org/abs/2403.06350) web text (60M characters per
language) and [Samanantar](https://arxiv.org/abs/2104.05596) English–Indic
sentence pairs (200k per language), decontaminated against all 1.09M evaluation
sentences. Unless stated otherwise, 30% of every batch is "mixed-in" text from
languages I want to keep: English and the other seven Indian languages.

**Evaluation.** Part one's suite, plus three public Indic benchmarks so reasoning
in the target languages is measured directly, not just English reasoning:
[IndicCOPA](https://arxiv.org/abs/2212.05409) (cause and effect, two choices,
chance 0.50), `sarvamai/arc-challenge-indic` (translated ARC-Challenge, four
choices, chance 0.25), and `alexandrainst/m_hellaswag` (eight Indian languages,
not Odia or Punjabi). All are scored as byte-normalized cloze, up to 500 items
per language (IndicCOPA has 448–449 for Gujarati, Hindi and Marathi).

**Hardware.** One M5 Pro, batch 4 × 512 tokens. The 6M-token LoRA runs took
1.2–1.3 hours each. For the 100M run I made training 1.85× faster (§9).

---

## 2. Train only the new rows

The safest possible training: only the 16k new embedding rows learn. Because the
transformer body and every old row are frozen, and the old rows decide how
English and the other languages are read, nothing about those languages can
change, except through one door. The output layer is tied to the embeddings, so
the new rows also become 16k new *candidates* at every prediction, and take a
little probability from everything else.

How little: English bits per byte moved by +0.02% after 24M tokens, Hindi by
+0.07%, the largest (Malayalam) by +0.12%. ARC, HellaSwag, PIQA and Belebele were identical to the base model.

<figure>
  <img src="/assets/images/indic-tokenizer/indic-tok-P2F3-t1-scaling.png"
       alt="Line chart of bits-per-byte change against the base model for five languages as embedding-only training grows from 1.5M to 24M tokens on a log scale. All five lines fall steadily. Odia crosses zero at about 5M tokens and reaches minus 13.5% at 24M. Punjabi, Telugu, Kannada and Gujarati end at plus 6.6 to plus 8.9%."
       style="max-width:100%;border-radius:6px;background:#0d1117;" />
  <figcaption style="text-align:center;color:#6e7681;font-size:0.85em;margin-top:6px;">
    Embedding-only training, one run with checkpoints, FLORES bits per byte against the base model. Every doubling of data closes about 25–30% of the remaining gap. <em>Measured.</em>
  </figcaption>
</figure>

Each doubling of data cuts the remaining gap by about 25–30%, and the curve was
still falling at 24M tokens (4.3 hours). If that rate held, Gujarati, Telugu,
Kannada and Punjabi would still be a few percent behind after several more
doublings. That's an extrapolation, not a measurement.

Odia is the exception, and it says something about when this approach pays. Odia
crosses the base model at 6M tokens and ends 13.5% *better*. Gemma's tokenizer was
worst at Odia (4.8 tokens per word), so the new tokens fix the most. For the
other four, Gemma already had usable pieces, and the frozen model already knew
how to read them.

**Takeaway:** if you need a model to get faster at a language with the least
risk to anything else, this is the option. It costs a tenth of a percent at most
on other languages and gives
the speed-up immediately. Quality comes slowly, quickest where the old tokenizer
was worst.

---

## 3. How to start a new token

A new token needs a starting embedding. The usual answer
([Hewitt, 2021](https://nlp.stanford.edu/~johnhew/vocab-expansion.html)) is the
average of the embeddings of the old pieces it replaces. I compared that with two
alternatives, same 6M-token embedding-only run:

| Start each new row as | Odia | Gujarati | Telugu | Kannada | Punjabi | English |
|---|---|---|---|---|---|---|
| mean of the pieces it replaces | **1.050** | **0.877** | **0.830** | **0.788** | **0.962** | **1.050** |
| mean, rescaled to a typical row length | 1.052 | 0.880 | 0.835 | 0.794 | 0.970 | 1.051 |
| random | 1.149 | 0.923 | 0.872 | 0.848 | 1.046 | 1.061 |

<p style="color:#6e7681;font-size:0.85em;">FLORES bits per byte after 6M tokens, lower is better.</p>

The plain mean wins; rescaling adds nothing. Random starts are 5–10% worse, and
they even hurt English by 1.3%, a language that never uses the new tokens. That's
the tied output layer again: until a random row is trained, it takes probability
from every prediction. The mean of real pieces starts close to where the model
expects a token to be.

---

## 4. Is it the tokenizer or the training?

Embedding-only training is safe but slow. The obvious next step is to let the
body adapt. But then there are two things changing at once. If the model
improves, is it the new tokens or just the extra training? So I ran a control:

- **L1:** LoRA rank 16 on every linear layer, *original* tokenizer, 6M tokens.
- **L2:** the same, *plus* the 16k new tokens and their rows.

Same data, same steps, same 30% mixed-in text.

| Run | Odia | Gujarati | Telugu | Kannada | Punjabi | English | 7 other Indic | Tokens on the 5 |
|---|---|---|---|---|---|---|---|---|
| Base | 1.058 | 0.747 | 0.693 | 0.663 | 0.774 | 1.047 | 0.719 | 159k |
| New rows only, 6M | 1.050 | 0.877 | 0.830 | 0.788 | 0.962 | 1.050 | 0.720 | 104k |
| **L1:** LoRA, original tokens | 0.859 | **0.706** | **0.659** | **0.619** | **0.733** | 1.059 | **0.695** | 159k |
| **L2:** LoRA + new tokens | **0.823** | 0.766 | 0.724 | 0.673 | 0.801 | 1.054 | 0.702 | **104k** |

<p style="color:#6e7681;font-size:0.85em;">FLORES bits per byte, lower is better. L2 here is the version with the packing fix from §5.</p>

**LoRA does the learning.** L1 beats the base model on every target language,
by 5–19%, and slightly improves the seven Indian languages it wasn't trained on.

**The new tokens buy speed and, at this budget, cost a little quality.** L2 needs
35% fewer tokens for the same text, so about 35% fewer decode steps. But outside
Odia it's 8–10% behind L1. Its 16k new rows start from a guess, and 6M tokens
aren't enough to learn them as well as the pieces Gemma already knew.

L2 actually saw *more* text than L1, and it still lagged. Needing 35% fewer tokens
means each token carries 1.53× as much text (159,314 ÷ 103,969), so the same 6M
tokens cover about 50% more of the five languages' text. That points at the new rows, not the data.
I didn't run the reverse control, equal words instead of equal tokens, which
would separate the two cleanly. The
training curves also showed L2 still improving faster than L1 at 6M, while L1 had
nearly flattened. That's what §9 tests.

---

## 5. The newline bug

My first LoRA runs had a problem I almost explained away. Every one of them
dropped ARC-Easy from 0.73 to about 0.40, a 33-point collapse, while English
bits per byte moved by only 1%. That's the shape of catastrophic forgetting, and
"LoRA on a small model forgets English reasoning" is a plausible story. I nearly
wrote it down.

What made me dig was the mismatch: a model that has forgotten how to reason
should also be worse at predicting English text, and this one barely was. So I
scored the same 500 ARC questions under four prompt templates:

<figure>
  <img src="/assets/images/indic-tokenizer/indic-tok-P2F4-newline-bug.png"
       alt="Grouped bar chart of ARC-Easy accuracy under four prompt templates for the base model and three LoRA models. With the eval template 'Question, newline, Answer', two LoRA models trained with newline packing score 0.43 and 0.40 against the base 0.73, while the LoRA model trained with end-of-sequence packing scores 0.69. With 'Question ... Answer' on one line, all four models score 0.68 to 0.72."
       style="max-width:100%;border-radius:6px;background:#0d1117;" />
  <figcaption style="text-align:center;color:#6e7681;font-size:0.85em;margin-top:6px;">
    Same models, same 500 ARC-Easy questions, four prompt templates. Without a newline in the prompt, the LoRA models lose only 2–3 points. <em>Measured.</em>
  </figcaption>
</figure>

Put the question and the answer on one line, and the LoRA models lose only 2–3
points. What the model had learned for these questions was largely intact; the
collapse depended on the prompt's format, specifically the newline.

The cause was in my data loader. To fill each 512-token training sequence, I
packed unrelated lines together joined by a bare `\n`. Millions of times, the
model saw a newline followed by text that had **nothing to do with what came
before**. It learned exactly that. Asked an ARC question ending in `\nAnswer:`,
the LoRA model continued with "1960 – The first episode of the television
series…". The run with no mixed-in data wrote "(a) (b) (c) (d)" and drifted
into Telugu.

The fix was one flag, `--doc-sep eos`: separate packed documents with
`<eos><bos>`, the model's own end-of-document and start-of-document tokens,
never a newline.

| L2 (LoRA + new tokens, 6M) | ARC-Easy | HellaSwag | PIQA | Belebele (en) | English bpb | bpb, 5 targets |
|---|---|---|---|---|---|---|
| Base (pruned to 160k) | 0.732 | 0.566 | 0.752 | 0.330 | 1.047 | 0.787 |
| Packed with `\n` | 0.398 | 0.570 | 0.684 | 0.275 | 1.055 | 0.759 |
| Packed with `<eos><bos>` | **0.688** | 0.558 | **0.740** | **0.310** | 1.054 | 0.757 |

Same Indic gains; the ARC loss shrinks from 33 points to 4, PIQA to within noise.

Two lessons, and I think both generalize well beyond this experiment:

1. **When packing, separate documents with EOS/BOS, never a bare newline.** A
   newline is a token like any other. Whatever you put after it, the model learns
   to expect.
2. **Bits per byte didn't see it at all.** FLORES sentences contain no newlines.
   A fluency metric can be blind to a failure that wrecks a benchmark. **Evaluate
   with more than one prompt format.**

L1 and the two runs in the next section were trained before the fix, so their
English benchmark scores are understated by the same mechanism. Their bits per
byte are unaffected, and that's what those sections compare.

---

## 6. How much mixed-in data?

Training on five languages shifts a body that serves all of them. The standard
defence is to mix in data you want to keep, often called replay. How much is
enough? Same LoRA + new tokens setup at 6M tokens, with 0%, 10% and 30% of the
training text coming from English and the other seven Indian languages:

<figure>
  <img src="/assets/images/indic-tokenizer/indic-tok-P2F5-replay.png"
       alt="Three bar charts of bits-per-byte change against base at 0%, 10% and 30% mixed-in data. Five target languages: minus 6.1, minus 5.3, minus 3.6%. Seven other Indian languages: plus 57.8, plus 0.5, minus 2.3%. English: plus 4.4, plus 2.2, plus 0.8%."
       style="max-width:100%;border-radius:6px;background:#0d1117;" />
  <figcaption style="text-align:center;color:#6e7681;font-size:0.85em;margin-top:6px;">
    LoRA + new tokens, 6M tokens, bits per byte against the base model. Each panel has its own scale. <em>Measured.</em>
  </figcaption>
</figure>

- **With nothing mixed in, the other Indian languages collapse:** 58% worse on
  average. Hindi went from 0.617 to 0.828 bits per byte, from training on
  *other* Indian languages. The body learned "Indic text means these five
  languages".
- **10% is enough to hold them at base. 30% makes them slightly better**, since some
  of what the model learns about the five transfers.
- The trade-off is small: going from 0% to 30% gives up about 2.5 points of the
  target-language gain and cuts the English damage from +4.4% to +0.8%.

**Takeaway:** 10% is the floor, 30% if you care about English. Romanized Hindi,
Bengali and Urdu got 2–3% worse in every run here: none of the mixed-in text was
romanized. If your users type in Latin script, mix some in. The 100M run did, and
romanized text improved.

---

## 7. What the tokenizer buys

<figure>
  <img src="/assets/images/indic-tokenizer/indic-tok-P2F2-tokens-per-word.png"
       alt="Horizontal bar chart of tokens per word for Odia, Punjabi, Kannada, Telugu, Gujarati, Hindi and English, for Gemma-3, our extended tokenizer and Sarvam-1. Odia: 4.78, 2.17, 2.36. Punjabi: 2.82, 1.73, 1.69. English: 1.26, 1.26, 1.47."
       style="max-width:100%;border-radius:6px;background:#0d1117;" />
  <figcaption style="text-align:center;color:#6e7681;font-size:0.85em;margin-top:6px;">
    Tokens per word on FLORES devtest. The extension brings the five scripts to Sarvam-1's level and leaves English and Hindi exactly as they were. <em>Measured.</em>
  </figcaption>
</figure>

Decode speed at batch 1, MLX on the M5 Pro. Each number is the median of three separate benchmark processes, each reporting the median of five runs after a warm-up run:

| Gemma-3 1B | tok/s bf16 | tok/s 8-bit | tok/s 4-bit | Weights (bf16) | Odia words/s | Hindi words/s |
|---|---|---|---|---|---|---|
| Original (262k) | 123 | 192 | 223 | 1,907 MB | 26 | 87 |
| Pruned (160k) | 136 | 207 | 225 | 1,682 MB | 28 | 97 |
| Pruned + 16k Indic (176k) | 132 | 204 | 230 | 1,718 MB | **61** | 94 |
| *Sarvam-1 2.5B (68k)* | 57 | 102 | 154 | 4,816 MB | 24 | 40 |

The two operations from these posts do different things:

- **Pruning makes each token cheaper:** +10% tokens/s in bf16, from reading fewer
  bytes per token.
- **Extension makes each word need fewer tokens:** against the pruned model, Odia
  goes from an estimated 28 to 61 words/s (2.1×; tokens/s measured, divided by FLORES
  tokens per word), Punjabi from 48 to 76, the other three by 18–29%. The 16k extra
  rows cost about 3% tokens/s against the pruned model, far less than they save.

Together, against the original Gemma: Odia 26 → 61 words/s (2.4×), Punjabi 1.8×, the
other three 1.3–1.4×. Averaged over the five, 38 → 62 words/s, 1.63× from the unrounded
numbers. That average is decode tokens/s divided by the mean tokens per word of the five
languages (a ratio of averages); averaging the five per-language speedups instead gives
1.64×.

Against Sarvam-1, which needs about as few tokens per word, our 176k model
generates **2.3× more words per second in bf16** (62 vs 27 on the five targets),
about 2× in 8-bit and 1.5× in 4-bit. It's the roofline again: Sarvam-1 reads 2.8×
more bytes per token. Per word, Gemma-3 1B read 6.2 GB of weights before these
changes; the extended model reads 3.7 GB; Sarvam-1 reads 10.1 GB. And there's no
smaller Sarvam. Its smallest LLM is Sarvam-1 itself (checked on Hugging Face,
December 2026).

---

## 8. Reasoning

The fluency gains above are real. The reasoning benchmarks never moved.

| Model | COPA, English | COPA, 5 targets | COPA, 7 other Indic | ARC-C, English | ARC-C, 5 targets |
|---|---|---|---|---|---|
| Gemma-3 1B, original | 0.774 | 0.515 | 0.533 | 0.368 | 0.257 |
| + 16k tokens, untrained | 0.774 | 0.498 | 0.532 | 0.368 | 0.237 |
| + new rows, 24M tokens | 0.774 | 0.502 | 0.532 | 0.368 | 0.251 |
| + LoRA, 6M tokens | 0.746 | 0.511 | 0.517 | 0.352 | 0.249 |
| + LoRA, 100M tokens | 0.720 | 0.531 | 0.516 | 0.304 | 0.243 |
| *Sarvam-1 (2.5B)* | **0.784** | **0.608** | **0.571** | **0.482** | **0.372** |

<p style="color:#6e7681;font-size:0.85em;">Byte-normalized accuracy, up to 500 items per language; one standard error is about 2 points on a single language. The five-language means aren't five times more precise: the languages are translations of the same questions, so their errors are correlated. Chance: COPA 0.50, ARC-Challenge 0.25.</p>

m_HellaSwag (four choices, chance 0.25) tells the same story where it exists:
on Gujarati, Telugu and Kannada the base model scores 0.31 / 0.31 / 0.29, and
after 100M tokens 0.32 / 0.31 / 0.30. Sarvam-1 scores 0.36 / 0.33 / 0.32.

**Gemma-3 1B is at chance on Indic reasoning before any change,** and stays there.
These benchmarks can show harm to English, and they did, but they couldn't show
a gain in the targets because there was nothing to start from. Sarvam-1 is above
chance in every Indian language except Urdu (COPA 0.44).

I don't think this means the tokenizer doesn't matter for reasoning. These are
three multiple-choice benchmarks, and a 1B base model can be weak at multiple
choice while its language modelling improves a lot. What they do show is narrower:
**a few tens of millions of tokens of web text didn't give a 1B model measurable
reasoning in a language where it started at chance.** Better
prediction of Odia text is a necessary step; it isn't the same thing. Sarvam-1 is
2.5× bigger and was pretrained on Indic text from the start.

---

## 9. Scaling to 100M tokens

Two things from the 6M runs suggested more data could change the picture: L2 was
still improving faster than L1 when it stopped, and Odia, where the tokens help
most, was already ahead. So I set up the biggest run this laptop could do
overnight:

- **LoRA + new rows**, the `<eos><bos>` fix, 30% mixed in (including 2% romanized Hindi).
- **100M tokens**, 48,750 steps: Sangraha web text in the five languages, plus
  Samanantar English–Indic sentence pairs as 25% of the target data. The pairs
  were my bet for reasoning: if the model sees the same sentence in English and
  Odia side by side, maybe what it knows in English transfers.
- Checks during training at 6, 12, 25, 50, 75 and 99M tokens, including COPA.

### Making training faster first

The first attempt ran at ~1,300 tokens/s in float32, about 21 hours. I stopped it
and measured two changes, each on its own, over 200 steps with the same data and
seed:

| Setup | Tokens/s | Loss at step 200 | Peak memory |
|---|---|---|---|
| float32 (as before) | ~1,300 | 4.128 | 24.5 GB |
| frozen body in bf16 | ~1,600 | 4.148 | 18.6 GB |
| **bf16 + compiled training step** | **~2,400** | 4.140 | 18.0 GB |
| bf16 + compiled, batch 8 | ~2,400 | — | 30.5 GB |

Two details made bf16 safe. The frozen weights are stored in bf16, the precision
Gemma ships in, so nothing is lost there. The LoRA weights and a float32 master
copy of the embedding table stay in float32, so the tiny updates to the new rows
still register, and the loss is computed in float32. `mx.compile` fuses the training step into one graph
instead of launching kernels one by one, which gave the bigger half. Same loss
within 0.5%, old embedding rows still exactly unchanged: 1.85× faster. Those
numbers are the training step alone, over 200 steps. End to end, the full run
took 11.2 hours for 100M tokens, about 2,500 tokens/s including data loading and
the six checks.

### What 100M tokens bought

<figure>
  <img src="/assets/images/indic-tokenizer/indic-tok-P2F6-l4-curve.png"
       alt="Two line charts against training tokens up to 100M. Left: bits per byte on news falls steadily from 0.811 to 0.682, passing the original Gemma's 0.787 between 12M and 25M tokens; speech transcripts start at 0.98, drop sharply between 25M and 50M, and end at 0.708, below Sarvam-1's 0.823. Right: COPA English falls from 0.742 to 0.714 by 25M and holds; COPA on the five targets stays between 0.50 and 0.53, near chance."
       style="max-width:100%;border-radius:6px;background:#0d1117;" />
  <figcaption style="text-align:center;color:#6e7681;font-size:0.85em;margin-top:6px;">
    Checks during the 100M-token run (bf16, so the third decimal can differ slightly from the final float32 evaluation). Dashed lines are the starting model and Sarvam-1. <em>Measured.</em>
  </figcaption>
</figure>

Final evaluation, float32, same suite as everything else:

| | bpb, 5 targets (news) | bpb, 5 targets (speech) | bpb, 7 other Indic | bpb, romanized | English bpb | ARC-Easy | PIQA | HellaSwag | COPA, 5 targets |
|---|---|---|---|---|---|---|---|---|---|
| Gemma-3 1B, original | 0.787 | 0.958 | 0.718 | 2.613 | 1.047 | 0.734 | 0.764 | 0.562 | 0.515 |
| LoRA + new tokens, 6M | 0.757 | 0.962 | 0.702 | 2.660 | 1.054 | 0.688 | 0.740 | 0.558 | 0.511 |
| **LoRA + new tokens, 100M** | **0.683** | **0.706** | **0.694** | **2.472** | 1.062 | 0.612 | 0.724 | 0.558 | 0.531 |
| *Sarvam-1 (2.5B)* | 0.599 | 0.823 | 0.748 | 2.005 | 1.127 | 0.794 | 0.778 | 0.566 | 0.608 |

**Fluency kept scaling.** News-text bits per byte fell at every check and closed
more than half the gap to Sarvam-1 (from 0.188 to 0.084), with less than half its
parameters. It also beats L1, LoRA without new tokens, by 4.5%. With enough data
the new tokens stop costing quality and start paying, which the 6M curves hinted at.

**On speech transcripts it beats Sarvam-1 in all five languages:** 0.706 vs
0.823 on average, and Odia 0.718 vs 0.879. One caveat matters here.
IndicVoices *train* transcripts were part of my training mix; the evaluation uses
the separate validation split, but the domain is the same, and Sarvam-1 may never
have seen conversational transcripts like these. Part of this lead is in-domain
data, not model quality. For a voice model, in-domain is the point, but it isn't
a fair head-to-head. It doesn't show that this 1B model is better than Sarvam-1;
it shows this adaptation does better on this speech evaluation.

The curve shows how much of it is in-domain. Speech bits per byte barely moved
for the first 25M tokens (0.980 → 0.949), then fell to 0.746 by 50M, while news
text fell smoothly the whole way. While writing this up I found out why. The
loader quirk from §1 queued each language's transcripts after its Wikipedia
text, and in this run that queue reached them at about 29–34M tokens and
finished them by about 60M. The drop lines up with the transcripts arriving, not
with anything the model learned about Indian languages in general. The small
bump back up at 75M (0.760), after the queue wrapped back to Wikipedia, fits the
same story.

**The other Indian languages improved too** (0.718 → 0.694), and romanized
text improved for the first time (2.613 → 2.472), from that 2% of romanized Hindi.

**Reasoning stayed at chance.** COPA on the five targets rose from 0.515 to
0.531. Per language: Odia 0.500 → 0.516, Gujarati 0.527 → 0.531, Telugu 0.548 →
0.540, Kannada 0.486 → 0.532, Punjabi 0.514 → 0.536. The standard error of that
1.6-point difference is about 1.4 points if all 2,448 items were independent,
and larger because they're translations of the same 500 questions. So it's at
most about one standard error: no measurable change. (An earlier draft said
"1.5 standard errors"; that divided by one model's error instead of the
difference's.) ARC-Challenge stayed at 0.24. The parallel data didn't carry English reasoning across, at least not at
this scale.

**English paid:** ARC-Easy −12 points, PIQA −4, COPA English −5. HellaSwag held.
On the checks run during training, the slide happened in the first 25M tokens,
while the learning rate was at its peak, and then stopped. More English in the
mix or a lower peak learning rate is the obvious next experiment.

---

## 10. What's still open

### What this establishes

Stated narrowly: **on Gemma-3 1B, adding 16k tokens for five Indian scripts
makes generation in those languages an estimated 1.2–2.1× faster than the
pruned model (1.5× on average), 1.3–2.4× faster than the original Gemma (1.6× on
average), and doesn't
change how any other language is tokenized. Training only the new rows leaves
every original weight untouched, moves other languages by at most 0.12%, and
recovers quality slowly. LoRA on the body plus the new rows, with 30% mixed-in data and
EOS-separated packing, reaches 13% better bits per byte than the original on news
text and 26% better on speech transcripts (partly from in-domain training data)
after 100M tokens on one laptop, at a cost of 4–12 points on English reasoning
benchmarks. None of these Gemma adaptations moved IndicCOPA, ARC-Challenge-Indic
or m_HellaSwag in the target languages off chance; Sarvam-1, for comparison, is
above chance on all three.**

So, can a better tokenizer make a model smarter? **On its own, no: it makes it
faster.** With training, it makes the model better at the language, and at
enough data, better than training without it. Neither moved a 1B model off
chance on the reasoning benchmarks I ran.

### Left for you to try

- **Fix the English cost.** Same 100M run with 40–50% mixed-in data, or a
  lower peak learning rate. Does ARC-Easy stay above 0.70?
- **How many new tokens per language?** 2k / 4k / 8k / 16k: where do returns stop?
- **Borrow instead of build.** Sarvam-30B keeps 239k of Gemma-3's tokens at the
  same ids and reuses about 23k slots, mostly for Gurmukhi, Odia, Kannada, Gujarati,
  Telugu and Malayalam, plus Meetei Mayek, Ol Chiki and Tibetan (part one, §1).
  Using its tokenizer on Gemma-3 and training only the reused rows would cut Odia
  tokens by 59% and Punjabi by 41% on FLORES, close to what my extension does. It
  isn't free, though: the slots it reuses held Korean, Thai, Japanese, Greek and
  Hebrew tokens, which then need several times as many tokens (part one, §1), and
  its merge order differs from Gemma's. It breaks the rule this series started
  with, unless those languages don't matter for your use.
- **Label-free training of new rows.** Train the extended model to match the
  original model's predictions on the same text: no labels needed, and the
  teacher already knows the language.
- **Equal words, not equal tokens.** Rerun §4 with both runs seeing the same
  text, to separate the new tokens from the extra text they let the model see.
- **A bigger base.** Gemma-3 4B has the same tokenizer, so every script here
  works unchanged. Is it above chance on IndicCOPA to begin with?
- **Score translation with chrF** instead of multiple choice: far more sensitive
  than Belebele for small models.

### Closing

Three things from this post changed how I'll work.

The tokenizer and the training do different jobs, and you can measure them
separately: one moves you right on the chart at the top, the other moves you
up. Conflating them is how you end up claiming a tokenizer made a model
"smarter" when it made it faster.

The biggest regression in the whole project was a newline in a data loader. It
was invisible to the metric I trusted most, and visible only because one
benchmark used a prompt format the others didn't.

And the honest result is the negative one. On one laptop, in a few nights, a 1B
model got meaningfully better and faster at five Indian languages, with
everything else checked. It didn't learn to reason in them. That's the line
between what anyone can do this way, and what still needs pretraining.

---

## Appendix: reproduce it

**All the code and results are in [indic-token-tax](https://github.com/akashicMarga/indic-token-tax)** (Apache-2.0):
every script, pinned to the library versions these runs used, a manifest of model
and dataset revisions, and every result file. `run_part2.sh` runs the 6M-token
experiments and `run_100m.sh` the 100M run. Its README lists the known issues,
including the loader quirk from §9 (fixed behind `--shuffle-sources`, off by
default so these numbers reproduce).

<details markdown="1">
<summary><strong>Scripts and settings</strong> (click to expand)</summary>

| Script | What it does |
|---|---|
| `extend_vocab.py` | Continues BPE on Gemma's merges for chosen scripts; new merges only inside those scripts, appended after all existing merges; checks that other languages encode to identical ids |
| `extend_model.py` | Adds the new embedding rows, initialized as the mean of the pieces each replaces |
| `train_new_rows.py` | MLX training: new rows only, or LoRA + rows. `--doc-sep eos`, `--mix`, `--replay`, `--parallel`, `--bf16-body`, `--compile`, `--resume`, checks during training |
| `build_corpus_100m.py` | Builds the 100M-token mix from Sangraha and Samanantar, decontaminated against every evaluation sentence |
| `eval_suite.py` | Part one's suite plus `--only indic`: IndicCOPA, ARC-Challenge-Indic, m_HellaSwag |
| `diag_arc.py` | ARC-Easy under four prompt templates, with generations (§5) |
| `bench_speed.py` | Batch-1 decode speed |

Training settings for every LoRA run: rank 16 on every linear layer, scale 20, no
dropout; Adam, learning rate 5e-5 for LoRA and 1e-3 for the new rows, warmup (100
steps for the 6M runs, 300 for the 100M run), then cosine decay; batch 4 × 512
tokens; seed 0. The embedding-only run (§2) used 1e-3 with an inverse-square-root
schedule, so every checkpoint along its curve is a fair stopping point. For new
runs, add `--shuffle-sources` (the loader fix) and `--doc-sep eos` (the packing fix).

The 100M run:

```bash
uv run train_new_rows.py --model ext_models/gemma-3-1b-pt-v160k-ext16k \
    --lora-rank 16 --steps 48750 --batch 4 --warmup 300 \
    --mix 100m --parallel 0.25 --replay 0.30 --doc-sep eos \
    --bf16-body --compile --eval-at 6 12 25 50 75 99 --eval-tasks \
    --ckpt-every 1000 --out ext_models/part2/L4_100m_parallel
```

</details>

---

## References

**Methods**

- [LoRA — Hu et al., 2021](https://arxiv.org/abs/2106.09685)
- [Initializing New Word Embeddings for Pretrained Language Models — Hewitt, 2021](https://nlp.stanford.edu/~johnhew/vocab-expansion.html)

**Data and benchmarks**

- [IndicLLMSuite (Sangraha) — Khan et al., 2024](https://arxiv.org/abs/2403.06350)
- [Samanantar — Ramesh et al., 2021](https://arxiv.org/abs/2104.05596)
- [IndicXTREME (IndicCOPA) — Doddapaneni et al., 2022](https://arxiv.org/abs/2212.05409)
- [ARC-Challenge, Indic translation — sarvamai/arc-challenge-indic](https://huggingface.co/datasets/sarvamai/arc-challenge-indic)
- [m_HellaSwag — alexandrainst/m_hellaswag](https://huggingface.co/datasets/alexandrainst/m_hellaswag)
- [FLORES-200 — NLLB Team, 2022](https://arxiv.org/abs/2207.04672) · [IndicVoices — Javed et al., 2024](https://arxiv.org/abs/2403.01926)

**Models and tools**

- [Gemma 3 Technical Report — Gemma Team, 2025](https://arxiv.org/abs/2503.19786)
- [Sarvam-1](https://huggingface.co/sarvamai/sarvam-1)
- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) — Apple
{% endraw %}
