---
layout: post
title: "The Token Tax: Measuring and Shrinking an LLM Vocabulary for Indian Languages"
categories: llm tokenizers indic
date: 2026-12-19 10:00:00 +0530
author: Akash Singh
description: >
  Part one of two on adapting open LLMs to Indian languages on one Mac, without
  breaking what they already know. Nine tokenizers measured on 13 languages, a
  vocabulary cut from 262k to 160k tokens with no measurable change on anything
  I target, a tokenizer bug that every token count missed, and the 4-bit
  quantization result most "4-bit is fine" claims don't check. No training in
  this post.
tags: [tokenizers, vocabulary-pruning, Indic, Hindi, Odia, Gemma-3, Sarvam, MLX, quantization, Apple-Silicon, evaluation]
---
{% raw %}
<figure>
  <img src="/assets/images/indic-tokenizer/indic-tok-P1F1-token-tax.png"
       alt="Heatmap of tokens per word for eight tokenizers across English and 12 Indian languages. English costs about 1.2 to 1.4 tokens per word everywhere. Sarvam-30B and Gemma-3 stay between 1.4 and 3.4 for most Indian languages, except Gemma on Odia at 4.9. Qwen3 and Llama-3.2 cost 7 to 17 tokens per word on most Indian languages."
       style="max-width:100%;border-radius:6px;background:#0d1117;" />
  <figcaption style="text-align:center;color:#6e7681;font-size:0.85em;margin-top:6px;">
    The same 1,012 FLORES sentences, eight tokenizers. English costs about 1.25 tokens per word everywhere. An Odia word costs 2 tokens with one tokenizer and 18 with another. <em>Measured.</em>
  </figcaption>
</figure>

The [last post](/speech/deep-learning/audio/2026/10/11/Every-Frame-Is-a-Memory-Read.html)
ended on a line I keep coming back to: decode is a memory read. Every token a
model generates costs one pass over its weights. For a voice agent that speaks
Hindi, Odia or Telugu, that turns a tokenizer question into a latency question:
**if a word costs four tokens instead of two, the model reads its weights twice
as often to say it.**

I want a small model, 1B parameters or under, that runs on a laptop or a phone
and speaks Indian languages well. Before training anything, I wanted to know
how much of the problem is the tokenizer, and how far I could get by only
measuring and cutting. This is that post. The next one adds tokens and trains.

The rule for both posts, which I set before running anything: **every change has
to boost, or at least not break.** Each one is measured against a fixed check
suite covering English, 12 Indian languages in news and speech registers,
romanized text, and the languages I'm *not* targeting. A change that helps Odia
by quietly breaking English doesn't count.

The short version:

- **The token tax is real, and it depends on the tokenizer far more than on the
  language.** The same Odia sentence costs 3.5× its English translation in
  Gemma-3, 1.4× in Sarvam-30B and 12.9× in the 131k vocabulary Sarvam-M and
  Nemotron-3-Nano share. Llama-3.2 and Qwen3 pay 6–7× across the board.
- **Several "Indic" tokenizers are built on older ones, going by their files.**
  Sarvam-30B keeps 239k of Gemma-3's tokens at the same ids and reuses about 23k
  slots, mostly for Indian scripts Gemma covered poorly; Gnani Evon is Nemotron-3-Nano's tokenizer plus
  32,000 Indic tokens, none of them Odia; Gemma-4 reuses Gemma-3's. These are
  observations from the published files, not anything the teams have told me.
- **Gemma-3's vocabulary can drop from 262k to 160k tokens with no measurable
  change** on English or any of the 12 Indian languages, in bits per byte or on
  reasoning benchmarks. Gemma-3 270M shrinks by 24%. Below ~130k, English breaks
  first; Indic never moves.
- **A pruned tokenizer passed every token-count check and still made Bengali 20%
  worse,** because the runtime silently dropped its normalizer. Test the
  tokenizer your runtime actually loads.
- **8-bit quantization costs nothing measurable on this suite. 4-bit costs
  Indian languages 3–13× what it costs English.** On Gemma-3 270M, English gets 10% worse and Indic 132% worse.
- **Pruning buys memory, not much speed:** 12% fewer weights, +11% decode speed
  on the 1B model in bf16, nothing measurable on the 270M.

### Results at a glance

| Change (Gemma-3) | Size | Decode speed (M5 Pro) | English | 12 Indian languages | Verdict |
|---|---|---|---|---|---|
| Prune vocab 262k → 160k | 270M: −24% params; 1B: −12% | 1B bf16: 123 → 136 tok/s | no change | no change | **safe default** |
| Prune to 131k | 270M: −31% | ≈ same | bpb +1%, PIQA −2 to −3 pts | no change | ok if English matters less |
| Prune to 98k | 270M: −39% | ≈ same | bpb +7%, ARC-Easy −6 to −9 pts | no change | breaks English |
| 8-bit (MLX) | −47% weights | 1B: 123 → 192 tok/s | ≤ 0.4% | ≤ 0.4% | **no measurable loss** |
| 4-bit (MLX) | −72% weights | 1B: 123 → 223 tok/s | bpb +4% (1B), +10% (270M) | bpb +11% (1B), **+132%** (270M) | avoid for Indic |
| 4-bit, embeddings kept bf16 | −50% weights (1B) | 1B: 195 tok/s | +2.5% (1B) | +6% (1B), +25% (270M) | halves the damage |

<p style="color:#6e7681;font-size:0.85em;">bpb = bits per byte, lower is better; defined in §2. "No change" means within ±0.7% bpb and within benchmark noise. Pruning numbers are for the unquantized models; quantization numbers are relative to bf16 of the same model.</p>

> **Prerequisites:** The speed argument comes from
> [Running Conversational AI Locally](/2026/03/04/Running-Conversational-AI-Locally.html)
> and [Every Frame Is a Memory Read](/speech/deep-learning/audio/2026/10/11/Every-Frame-Is-a-Memory-Read.html):
> at batch 1, decode time is roughly the bytes read per token divided by memory
> bandwidth. If "BPE merges", "tied embeddings" and "logits" are familiar,
> you're ready.

---

## Contents

1. [The token tax](#1-the-token-tax)
2. [The check suite: boost, don't break](#2-the-check-suite)
3. [Choosing a base by measuring](#3-choosing-a-base-by-measuring)
4. [Shrinking the vocabulary](#4-shrinking-the-vocabulary)
5. [The bug no token count caught](#5-the-bug-no-token-count-caught)
6. [Quantization: 8-bit costs nothing measurable, 4-bit does](#6-quantization)
7. [What pruning buys: memory, speed, bytes](#7-what-pruning-buys)
8. [A teaser: adding tokens instead of removing them](#8-a-teaser)
9. [What's still open](#9-whats-still-open)

[Appendix: reproduce it](#appendix-reproduce-it)

---

## 1. The token tax

A tokenizer turns text into the integer ids the model reads and writes. Byte-pair
encoding (BPE), which almost every open model uses, learns its vocabulary by
repeatedly merging the most frequent adjacent pieces in its training text. A
language that was common in that text ends up with whole words as single tokens;
a rare one gets split into syllables, characters, or raw bytes.

That cost has a name in the literature, the *token tax*
([Petrov et al., 2023](https://arxiv.org/abs/2305.15425);
[Ahia et al., 2023](https://arxiv.org/abs/2305.13707)): the same meaning costs
more tokens in some languages than others. More tokens means more decode steps,
more KV cache, less text in the context window, and higher API bills.

I measured it on [FLORES-200](https://arxiv.org/abs/2207.04672) devtest: 1,012
sentences translated into every language, so each language says exactly the same
thing. Two numbers:

- **Tokens per word:** tokens divided by whitespace-separated words.
- **Tax vs English:** tokens for the language divided by tokens for the English
  version of the same sentences. This one compares across languages fairly,
  because word boundaries work differently in each.

| Tokenizer | Vocab | Hindi | Bengali | Gujarati | Punjabi | Odia | Tamil | Telugu | Kannada | Urdu | Indic mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Sarvam-30B / 105B | 262k | 1.31 | 1.21 | 1.50 | 1.56 | 1.43 | 1.47 | 1.45 | 1.51 | 1.52 | **1.50** |
| Gemma-3 | 262k | 1.31 | 1.21 | 1.86 | 2.69 | **3.51** | 1.47 | 1.78 | 1.92 | 1.52 | **1.88** |
| Sarvam-1 | 68k | 1.14 | 1.28 | 1.20 | 1.39 | 1.46 | 1.16 | 1.15 | 1.22 | **7.39** | **1.90** |
| GPT-4o (o200k) | 200k | 1.57 | 1.70 | 1.79 | 2.62 | 4.98 | 1.98 | 1.93 | 1.97 | 1.65 | **2.16** |
| Gnani Evon v3.3 | 163k | 1.51 | 1.45 | 1.46 | 2.97 | 12.87 | 1.36 | 1.37 | 1.41 | 1.75 | **2.61** |
| Sarvam-M / Nemotron-3 (Tekken) | 131k | 1.80 | 2.05 | 2.72 | 2.97 | 12.87 | 2.18 | 2.26 | 2.21 | 1.75 | **3.23** |
| Qwen3 | 152k | 4.42 | 5.03 | 6.74 | 7.28 | 9.70 | 6.11 | 6.99 | 6.92 | 3.15 | **6.13** |
| Llama-3.2 | 128k | 2.52 | 5.76 | 7.67 | 7.81 | 12.16 | 7.65 | 8.29 | 8.86 | 3.07 | **6.80** |

<p style="color:#6e7681;font-size:0.85em;">Tokens for each language ÷ tokens for the same English sentences. 1.00 would mean no tax. Indic mean is over all 12 languages (Marathi, Assamese and Malayalam omitted from this table for width; they're in the figure above).</p>

Three things stood out.

**The tax is about the tokenizer, not the language.** Odia costs 1.43× English in
Sarvam-30B and 12.87× in Tekken. Nothing about Odia changed; one vocabulary has
Odia tokens and the other mostly falls back to bytes. Gemma-3 is good for Hindi,
Bengali, Tamil and Urdu, worst on Odia (3.5×) and Punjabi (2.7×), and middling
on Kannada, Gujarati, Malayalam and Telugu.

**Several "Indic" tokenizers are built on older ones.** Some rows of the table
matched each other exactly, on a thousand sentences, which made me curious. So
I opened the tokenizer files themselves and compared each token, its id, and
the merge list. What follows is what those published files show. I haven't
asked any of these teams how they built their tokenizers, and where I guess at
the reason, I say so.

- **Sarvam-M and Nemotron-3-Nano use the same vocabulary.** All 131,072 ids and
  all 269,443 merges match, in the same order; only 10 special-token slots differ.
  It has the size of Mistral's "Tekken" vocabulary, and I'll call it that in this
  post, but I didn't compare it against Mistral's own file.
- **Gnani Evon v3.3 is Nemotron-3-Nano's tokenizer with 32,000 tokens added at
  the end.** Its first 131,072 ids match Nemotron-3-Nano's exactly, special
  tokens included, and its merge list is Nemotron's followed by 31,999 new
  ones. The new tokens cover seven scripts: Malayalam, Telugu, Devanagari,
  Bengali, Kannada, Tamil and Gujarati, 3,900–5,500 each. None are Odia or
  Gurmukhi, and the base vocabulary has no Odia tokens at all. That's why Gnani
  costs exactly what Tekken costs on Odia, Punjabi and Urdu. The identical
  tokenizer and the "30B-A3B" in both model names suggest Evon was trained from
  Nemotron-3-Nano. That's my guess, not something I've confirmed.
- **Sarvam-30B/105B is Gemma-3's vocabulary with about 23k slots reused.**
  239,314 tokens keep the same text at the same id. The slots that changed
  mostly held Korean, Thai, Japanese, Greek and Hebrew tokens. They now hold
  Punjabi (Gurmukhi), Odia, Kannada, Gujarati, Telugu and Malayalam tokens
  (2,000–3,600 each), plus Meetei Mayek, Ol Chiki and Tibetan. Odia goes from
  115 tokens in Gemma-3 to 3,449. The Devanagari, Bengali, Tamil and Urdu
  (Arabic-script) tokens are untouched, which is why its counts on Hindi,
  Marathi, Bengali, Assamese, Tamil and Urdu equal Gemma's exactly. The merge
  list is a different matter: only its first 3,225 merges match Gemma-3's, and the
  two lists have different lengths (513,738 vs 514,906). The token set is mostly
  Gemma's; the order in which pieces merge was rebuilt.
- **Gemma-4 uses Gemma-3's tokenizer.** The 514,906 merges are identical and
  in the same order. The only ids that changed are special-token slots, mostly
  unused placeholders turned into tool-calling tokens. Ordinary text encodes
  identically, which is also what I measured.

The Gemma-4 result matters for anyone choosing a base: the tokenizer, and so
the token tax, didn't change between Gemma generations. The Sarvam-30B one
told me something useful for part two. Sarvam fixed Gemma's weak scripts by
*editing* Gemma's vocabulary, not replacing it. They gave up tokens for
languages they didn't need and used the freed slots for the scripts they did.
The cost lands on those languages: on a few sentences of my own, Sarvam-30B's
tokenizer needs 2.6–9.5× as many tokens as Gemma-3's for Korean, Thai, Japanese,
Greek, Hebrew and Amharic (a rough check, not FLORES), while English, Hindi,
Bengali and Tamil encode almost exactly as in Gemma-3.
That's a recipe anyone can copy.

**Sarvam-1 is the compact outlier.** With 68k tokens, a quarter of Gemma's, it's
as efficient as the best 262k vocabularies on the Brahmic scripts. The price is
Urdu, which it barely covers (7.4× English), and English itself, which costs it
about 15% more tokens than Gemma. Urdu isn't one of the 10 languages its
[model card](https://huggingface.co/sarvamai/sarvam-1) lists, so that gap looks
like a deliberate choice rather than a flaw.

### Spoken text is cheaper than news

FLORES is formal news-style text. A voice agent hears something else: orders,
UPI payments, OTPs, addresses, code-mixed English. I wrote a small probe set, 15
voice-assistant utterances in 12 languages and four registers: native script,
code-mixed with English loanwords in the native script (what speech-to-text
typically outputs), code-mixed with English kept in Latin script (how people
chat), and fully romanized.

| Tokenizer | native | English words in native script | English words in Latin script | romanized | FLORES (formal) |
|---|---|---|---|---|---|
| Sarvam-30B / 105B | 1.30 | 1.42 | 1.05 | 1.20 | 1.50 |
| Gemma-3 / Gemma-4 | 1.62 | 1.71 | 1.19 | 1.20 | 1.88 |
| Sarvam-1 | 1.71 | 1.76 | 1.32 | 1.47 | 1.90 |
| Sarvam-M (Tekken) | 2.82 | 2.86 | 1.80 | 1.28 | 3.23 |

<p style="color:#6e7681;font-size:0.85em;">Tax vs English, mean of 12 languages. I wrote these sentences myself and native speakers haven't checked them; 15 per language, so a few percent is noise. Treat it as a probe, not a leaderboard.</p>

Everyday speech has a lower tax than news for every tokenizer: common words get
merged, news vocabulary doesn't. Code-mixing isn't the problem it's often made
out to be: English words in Latin script are the *cheapest* register. The one
weakness that shows up only here is Sarvam-1 on romanized text, about 22% worse
than Gemma. If your users type Hinglish, that's where it loses.

### A trick that doesn't work: map every script onto Devanagari

Indian Brahmic scripts are close to letter-for-letter transliterations of each
other, so one tempting fix is to map Odia or Tamil onto Devanagari before
tokenizing and let the Hindi merges do the work. It helps weak tokenizers: 59%
fewer tokens for Llama-3.2, 26% for Qwen3. For every tokenizer with real Indic
coverage it makes things *worse*, by 30–78%, and worst for Tamil (+130% to +194%).
Mapped text doesn't follow Hindi letter patterns, so Hindi merges don't fire. And
even after mapping, Llama (4.8 tokens per word) is still worse than Gemma in
native script.

---

## 2. The check suite

Token counts say what a change costs. They don't say whether the model got
worse. For that I used one fixed suite for every experiment in both posts, run
in MLX on an M5 Pro (64 GB):

| What | Data | Why |
|---|---|---|
| **Bits per byte** on news text | FLORES-200 devtest, 500 sentences each: English, 12 Indian languages, and 6 languages I'm *not* targeting (French, German, Russian, Chinese, Japanese, Arabic) | The most sensitive signal; comparable across tokenizers |
| **Bits per byte** on speech transcripts | [IndicVoices](https://arxiv.org/abs/2403.01926) validation, 300 utterances per language | Closer to what a voice model sees |
| **Bits per byte** on romanized text | Romanized Hindi, Bengali, Urdu passages from Belebele | Catches damage to Latin-script Indic |
| Reading comprehension | [Belebele](https://arxiv.org/abs/2308.16884), 200 questions × 13 languages | |
| English reasoning | ARC-Easy, HellaSwag, PIQA, 500 items each | Catches damage to English |

**Bits per byte (bpb)** is the model's average surprise per byte of UTF-8 text:
the total negative log-likelihood of a sentence, in bits, divided by its length
in bytes. Lower is better. Unlike perplexity, it doesn't depend on the tokenizer,
so a model with 160k tokens and a model with 262k tokens are scored on exactly
the same thing. Every experiment in these posts changes the tokenizer, so this
is the metric everything hangs on.

The benchmarks are scored as cloze: the model's log-likelihood of each answer,
normalized by its length in bytes, highest wins. That keeps scoring identical
across tokenizers too.

**What counts as noise.** About ±2 accuracy points on the English tasks (500
items), ±3 on Belebele (200), and bpb differences under ~0.3%. I treat anything
inside those as "no change". These are the resolution of the measurement, not a
formal equivalence test: I didn't keep per-sentence scores, so there are no
confidence intervals or paired tests here. "No change" means "too small for this
suite to see", not "proven identical".

**One honest limitation, up front.** Belebele is at chance for Gemma-3 270M and
1B: about 27% on a four-way task. At this size it can't show a gain, only
damage. Bits per byte is the signal that moves. Sarvam-1 (2.5B), built for
Indian languages, scores 33% on Indic Belebele and 46% on English.

---

## 3. Choosing a base by measuring

The obvious candidates for a small Indic model are Gemma-3 (270M, 1B, 4B) and
Sarvam-1. Its card describes it as a 2B model optimized for 10 Indian
languages, not including Assamese or Urdu. Its weights come to 2.5B parameters,
because its input and output embedding tables are separate, so I call it 2.5B
below. Per language:

| Language | Tokens/word, Gemma-3 | Tokens/word, Sarvam-1 | bpb, Gemma-3 1B | bpb, Sarvam-1 2.5B | Sarvam vs Gemma |
|---|---|---|---|---|---|
| English | 1.24 | 1.43 | 1.047 | 1.127 | +8% |
| Hindi | 1.39 | 1.40 | 0.617 | 0.556 | −10% |
| Bengali | 1.68 | 2.07 | 0.640 | 0.654 | +2% |
| Assamese | 2.82 | 4.76 | 0.933 | 0.981 | +5% |
| Gujarati | 2.42 | 1.81 | 0.748 | 0.584 | −22% |
| Odia | **4.85** | 2.35 | 1.061 | 0.588 | **−45%** |
| Tamil | 2.37 | 2.17 | 0.554 | 0.473 | −15% |
| Telugu | 2.84 | 2.14 | 0.693 | 0.563 | −19% |
| Kannada | 3.24 | 2.37 | 0.664 | 0.562 | −15% |
| Urdu | 1.49 | **8.40** | 1.016 | 1.521 | **+50%** |

<p style="color:#6e7681;font-size:0.85em;">FLORES devtest. Marathi, Punjabi and Malayalam follow the same pattern (Sarvam better by 9–18%).</p>

Sarvam-1 is better where its tokenizer is better, and worse where it isn't: 45%
better on Odia, where Gemma needs twice the tokens, and 50% worse on Urdu, where
Sarvam-1 falls back to bytes. Bengali and Assamese, where Gemma's tokenizer is
better, are a wash. That's not proof the tokenizer *causes* the quality gap. Sarvam-1
is 2.5× bigger, and its card reports about 2 trillion Indic training tokens;
Gemma doesn't publish its Indic share. But it was the hypothesis I
took into part two: **does fixing Gemma's tokenizer for its weak scripts
close the gap?**

First, though, the cheaper question: how much of Gemma's vocabulary do I even need?

---

## 4. Shrinking the vocabulary

Gemma-3 has a 262,144-token vocabulary built for 140+ languages. A model that only
needs English and Indian languages carries a lot of rows it will never use.
On a small model, those rows are most of the model:

| Model | Embedding table (262k × hidden) | Share of parameters |
|---|---|---|
| Gemma-3 270M | 262,144 × 640 = 168M | **63%** |
| Gemma-3 1B | 262,144 × 1,152 = 302M | 30% |

Gemma ties its input embedding to its output layer: the same matrix turns token
ids into vectors on the way in, and turns the last hidden state into one score
per vocabulary entry on the way out. That second use is why the vocabulary
matters for speed. Every generated token, the model multiplies its final hidden
state against the *whole* table, 262k rows, to score every possible next token.

### How the pruning works

Removing tokens from a BPE vocabulary is easy to get subtly wrong. If you drop a
token that some kept token is built from, text that used to encode one way now
encodes differently, and the model sees sequences it never trained on. My
procedure (`prune_gemma_vocab.py`):

1. **Count usage** on a corpus that looks like deployment: Wikipedia in all 13
   languages (about 12M characters each, 32M for English), romanized Indic
   ([Dakshina](https://arxiv.org/abs/2007.01176) sentences,
   [Aksharantar](https://arxiv.org/abs/2205.03018) words), IndicVoices *train*
   transcripts, and 300k lines of romanized Hindi chat.
2. **Rank tokens** by their summed relative frequency across sources, English
   weighted ×3 because English is the language every user code-mixes in. The ×3
   is a judgement call, not a tuned value. It only decides the order of tokens,
   so it matters for the smaller sizes below; at 160k every used token is kept
   whatever the weights.
3. **Grow the vocabulary in rank order, with closure:** each token brings along
   every vocabulary token that's a substring of it, because BPE can only build a
   token from smaller pieces. So any text made only of kept tokens encodes
   *exactly* as it did with the full vocabulary.
4. **Always keep** the 256 byte-fallback tokens (so nothing is ever
   unencodable) and the control tokens. Drop the 6,242 `<unused>` placeholders.
5. **Slice the model** (`slice_gemma.py`): keep the embedding rows for kept ids,
   remap, and verify. The logits (the scores before softmax) at kept ids are
   bit-identical to the full model's. The probabilities aren't quite: softmax now
   normalizes over the smaller vocabulary, so the kept tokens share the
   probability the removed ones used to take. More on that effect below.

Nothing is retrained. This takes minutes.

<figure>
  <img src="/assets/images/indic-tokenizer/indic-tok-P1F2-prune-curve.png"
       alt="Two line charts of bits-per-byte change against vocabulary size for Gemma-3 270M and 1B. English rises sharply below 131k tokens, to +28% at 65k on 270M and +6.8% at 98k on 1B. Indic news and speech lines stay within about 1% of zero at every size."
       style="max-width:100%;border-radius:6px;background:#0d1117;" />
  <figcaption style="text-align:center;color:#6e7681;font-size:0.85em;margin-top:6px;">
    Change in bits per byte as the vocabulary shrinks. The 12 Indian languages, in both news and speech text, never move by more than ~1%. English is the language that breaks. Labels under each size show the parameters saved. <em>Measured.</em>
  </figcaption>
</figure>

### What 160k costs: nothing measurable

The natural cut-off is to keep every token my counting corpus uses at all, about
150k, plus the smaller pieces those are built from, the nukta twins from §5, and
the byte and control tokens: 159,721 in total. At that size:

| Gemma-3 1B | Original (262k) | Pruned (160k) |
|---|---|---|
| Parameters | 999.9M | 881.9M (−12%) |
| bpb, English | 1.0466 | 1.0471 (+0.0%) |
| bpb, 12 Indic, news | 0.7471 | 0.7472 (+0.0%) |
| bpb, 12 Indic, speech | 0.8806 | 0.8798 (−0.1%) |
| bpb, romanized | 2.6126 | 2.6124 (−0.0%) |
| ARC-Easy / HellaSwag / PIQA | 0.734 / 0.562 / 0.764 | 0.732 / 0.566 / 0.752 |
| Belebele, English / Indic | 0.330 / 0.272 | 0.330 / 0.273 |

On Gemma-3 270M the same cut saves 24% of the parameters (268M → 203M), again
with nothing measurable on anything I target.

The speech transcripts come out *slightly better* at every pruned size (−0.1 to
−0.3% bpb). That's the softmax: the model no longer spends probability on 100k
tokens that can't appear, so the right ones get a little more.

### Below 131k, English breaks, and token counts hide how badly

| Vocab | 270M params | English bpb | 270M ARC-Easy | 1B ARC-Easy | 12 Indic bpb |
|---|---|---|---|---|---|
| 262k (original) | 268M | — | 0.596 | 0.734 | — |
| 160k | 203M (−24%) | +0.1% | −0.2 | −0.2 | +0.0% |
| 131k | 184M (−31%) | +1.0% | −1.4 | −2.0 | −0.1% |
| 98k | 163M (−39%) | +7.2% | −9.4 | −6.4 | +0.1% |
| 64k | 142M (−47%) | +28.1% | −16.0 | — | +1.4% |

<p style="color:#6e7681;font-size:0.85em;">English bpb and Indic bpb for 270M; the 1B follows the same curve (+6.8% English bpb at 98k).</p>

I expected the Indic languages to be the first casualties. They're the last.
English Wikipedia alone uses 89k distinct Gemma tokens. English has a huge long
tail of rare words, names and technical terms, and every one of them was its own
token.

The token counts were misleading. At 98k, English text needs only 2.7% more tokens;
bits per byte got 7% worse. At 64k, 10.4% more tokens cost 28%. A
pruned tokenizer doesn't just make text longer. It splits words in ways the model
rarely saw in training, and the model is much worse at reading those. **Pick the
vocabulary size with a quality metric, never with a token count.**

### The price: languages you didn't plan for

Pruning is specialization. At 160k, French, German, Arabic, Russian, Chinese and
Japanese get 1.2–3.3× worse bits per byte. The model still *can* encode them,
via byte fallback, but it reads them in pieces it never trained on. Prune only
when you know the deployment languages.

The same structural point has a useful side effect. A pruned vocabulary *can't*
emit the tokens you removed. I've seen large multilingual models drift into
Chinese or Japanese tokens mid-conversation in an Indian language, especially
around tool calls. Pruning, or simply masking those token ids at generation
time, makes that impossible. I haven't measured this; it's in §9 as something to try.

---

## 5. The bug no token count caught

My first pruned tokenizer (v1) had one extra feature: a Unicode NFC normalizer.
The reason was sound. Wikipedia and IndicVoices store letters with a nukta (the
dot below, as in क़ or য়) decomposed into two codepoints, while FLORES often
uses the single precomposed codepoint. Counting on one spelling and evaluating on
the other made Bengali 15–18% worse in token counts, and NFC fixed it.

Every token-count check passed. Then I ran the models:

<figure>
  <img src="/assets/images/indic-tokenizer/indic-tok-P1F3-nfc-bug.png"
       alt="Horizontal bar chart of bits-per-byte change for six languages. With the v1 tokenizer, Bengali is 19.8% worse, Assamese 11.4%, Punjabi 8.7%, Hindi 3.0%. With the v2 tokenizer all are within about 1.4%."
       style="max-width:100%;border-radius:6px;background:#0d1117;" />
  <figcaption style="text-align:center;color:#6e7681;font-size:0.85em;margin-top:6px;">
    Gemma-3 270M pruned to 98k. v1 added an NFC normalizer that the runtime silently dropped; v2 keeps both spellings of every nukta letter instead. <em>Measured.</em>
  </figcaption>
</figure>

The `tokenizers` library honoured the normalizer. But `transformers`, and so
`mlx-lm` which uses it, rebuilds the Gemma tokenizer from its own template and
**drops custom normalizers without a warning**. In the runtime, precomposed nukta
letters went to raw bytes, because the pruned vocabulary had kept only the
decomposed versions.

The fix (v2) uses no extra normalizer. Each kept token keeps its "twin", the
other spelling, which Gemma's vocabulary already contains. And `slice_gemma.py`
now refuses to write a model unless `AutoTokenizer`, the class the runtime loads,
encodes 5,700 test sentences exactly like `tokenizer.json`.

The general lesson is the one I keep relearning: **test the artifact your runtime
actually loads, not the one you built.** The tokenizer I measured and the
tokenizer the model used were different objects, and only an end-to-end quality
metric noticed.

---

## 6. Quantization

A small model on a phone will be quantized, so the same suite ran on MLX's
8-bit and 4-bit affine quantization (group size 64), for both the original and the
pruned models.

<figure>
  <img src="/assets/images/indic-tokenizer/indic-tok-P1F4-quant.png"
       alt="Grouped bar charts for Gemma-3 270M and 1B showing bits-per-byte change from quantization. 8-bit changes everything by under half a percent. 4-bit on 270M makes English 10% worse and Indic 132% worse; on 1B English 4% and Indic 11%. Keeping embeddings in bf16 roughly halves the Indic damage."
       style="max-width:100%;border-radius:6px;background:#0d1117;" />
  <figcaption style="text-align:center;color:#6e7681;font-size:0.85em;margin-top:6px;">
    Change in bits per byte against bf16 of the same model. Note the different scales: the 270M panel goes to +132%. <em>Measured.</em>
  </figcaption>
</figure>

**8-bit costs nothing measurable.** Every metric stays within 0.4%, for every
language and both sizes, pruned or not. That's "lossless on this suite", not a
guarantee for every task. It halves the weights and speeds up decode by 14% on 270M
and 56% on 1B.

**4-bit hurts Indian languages 3–13× more than English.** On the 270M model,
English bits per byte get 10% worse and the Indic average 132% worse: more than
double. On 1B, English +3.8% and Indic +10.6%. English benchmarks drop too
(ARC-Easy −12 points on 270M), but a "4-bit is fine" claim checked only on English
benchmarks would miss the much larger Indic loss.

**Keeping the embedding table in bf16 halves the damage, but doesn't remove it**
(270M Indic +25%, 1B +6%). The quantized transformer body also costs Indic more
than English. My guess is that the representations the model built for
lower-resource languages are less redundant, so rounding them hurts more. I
haven't tested that.

**Pruning and quantization stack cleanly.** Each quantization costs the pruned
model exactly what it costs the original, to the decimal. And pruning matters
*more* once you quantize with bf16 embeddings, because the embedding table is a
bigger share of what's left: Gemma-3 1B at 4-bit with bf16 embeddings goes from
951 MB to 726 MB (−24%).

---

## 7. What pruning buys

<figure>
  <img src="/assets/images/indic-tokenizer/indic-tok-P1F5-speed-memory.png"
       alt="Two bar charts for Gemma-3 1B. Left: weights in MB for original and pruned at bf16, 8-bit and 4-bit: 1907 vs 1682, 1013 vs 894, 537 vs 473. Right: decode tokens per second: 123 vs 136, 192 vs 207, 223 vs 225."
       style="max-width:100%;border-radius:6px;background:#0d1117;" />
  <figcaption style="text-align:center;color:#6e7681;font-size:0.85em;margin-top:6px;">
    Gemma-3 1B, original vs pruned to 160k, MLX on an M5 Pro, batch 1, 512-token prompt, 256 generated tokens. Each number is the median of three separate benchmark processes, each reporting the median of five runs after a warm-up run. <em>Measured.</em>
  </figcaption>
</figure>

The roofline argument from the earlier posts predicts the speed-up: decode reads
every weight once per token, so 12% fewer bytes should mean about 12% more tokens
per second. In bf16 the 1B model goes from 123 to 136 tokens/s (+11%): close to
the prediction. In 8-bit it's +8%. In 4-bit it's +1%. The quantized body is so
small by then that fixed per-step overhead dominates.

The 270M model doesn't speed up at all: it runs at about 280–330 tokens/s
whatever the vocabulary or precision. Pruning cuts its bytes read per token by 24%
(511 → 386 MB in bf16), but at that size each step is bound by kernel launches and
per-step overhead, not by memory traffic. Same lesson as the speech-model post:
**the roofline tells you the ceiling, not that you're at it.**

| Recommended, no training | Weights | Decode speed | Quality change |
|---|---|---|---|
| Gemma-3 1B, pruned 160k, 8-bit | 894 MB | 207 tok/s | none measurable |
| Gemma-3 270M, pruned 160k, 8-bit | 205 MB | ~312 tok/s | none measurable |

So pruning is mainly a memory and disk win, not a speed win. For a phone, or for a
voice model that will also need room for audio tokens, memory is the binding
constraint. But if I want Odia to be *fast*, removing tokens doesn't help. Odia
still costs 4.85 tokens per word. That needs the opposite operation.

---

## 8. A teaser

What if, instead of removing tokens, I add the ones Gemma is missing?

I continued BPE training on top of Gemma's own merges for Odia, Gujarati,
Telugu, Kannada and Punjabi, the five languages where Sarvam-1's tokenizer beats
Gemma's by the most, on Wikipedia and IndicVoices transcripts, and
appended **16,384 new tokens** to the 160k pruned vocabulary. New merges are only
allowed inside those five scripts and come after every existing merge. English,
Hindi and the other seven languages encode to exactly the same ids as before. I
checked on 5,700 sentences. Each new embedding row starts as the average of the
old pieces it replaces.

| Language | Tokens per word, before → after |
|---|---|
| Odia | 4.78 → 2.17 (−55%) |
| Punjabi | 2.82 → 1.73 (−39%) |
| Kannada | 3.25 → 2.46 (−24%) |
| Gujarati | 2.46 → 1.98 (−19%) |
| Telugu | 2.86 → 2.35 (−18%) |

<p style="color:#6e7681;font-size:0.85em;">FLORES devtest, first 500 sentences. Odia now needs fewer tokens than Sarvam-1's tokenizer (2.35).</p>

That's 2.2× fewer decode steps for Odia. Steps aren't speed, but here they nearly
are: part two measures decode at 132 tokens/s with the 16k extra rows against 136
without, so Odia comes out at an estimated 2.2× more words per second. Then I
evaluated quality, and
the new tokens made things *worse*: Punjabi bits per byte went from 0.774 to
1.385 (+79%). That's expected. The model has never seen these tokens, and an
averaged embedding is a guess.

Training only the 16k new rows for an hour (6M tokens, the transformer frozen)
recovered most of it, but not all: Odia broke even (−1%), and Gujarati, Telugu,
Kannada and Punjabi stayed 17–24% worse than the original. English didn't
move.

So my working answer, going into part two: **a better tokenizer gives you speed,
not intelligence.** Or does it, if you train the model with it? That's
[the next post](/llm/tokenizers/indic/2026/12/19/Can-a-Better-Tokenizer-Make-a-Model-Smarter.html).

---

## 9. What's still open

### What this establishes

Stated as narrowly as the evidence allows: **on Gemma-3 270M and 1B, pruning the
vocabulary from 262k to the 160k tokens an English + 12-Indian-language corpus
uses changes nothing measurable on held-out English, Indic news, Indic speech or
romanized Indic text, or on English reasoning benchmarks; it removes 24% (270M) or
12% (1B) of the parameters, and specializes the model away from languages outside
that corpus.** 8-bit MLX quantization shows no measurable loss on the same
suite; 4-bit does, and costs Indian languages several times more than English. All quality
results are automatic metrics; Belebele is at chance at this size, so the suite
can show damage to Indic reasoning but not gains.

### Left for you to try

Each of these is a weekend or less on a laptop, and I'd like to know the answer:

- **Prune your own model for your own languages.** The method needs a corpus that
  looks like your deployment and the check suite; nothing else is specific to
  Gemma or Indian languages.
- **Count on conversational English.** At 64k, what's left is English and
  romanized text (+5.9% to +10.6% more tokens). A vocabulary counted on chat
  English instead of Wikipedia may hold up much better at small sizes.
- **Heal an aggressive prune.** Train only the embedding rows of a 64k or 98k
  model on English text and see how much of the English loss comes back.
- **Masking as a guardrail.** On a large model that drifts into other scripts,
  mask the token ids outside your languages at generation time. It costs nothing
  and needs no new weights. Does it fix the drift, and does it cost quality?
- **Safe 4-bit for Indic.** Mixed precision per layer: which layers carry the Indic
  damage?
- **Speculative decoding.** A pruned 270M drafting for a pruned 1B or 4B: same
  tokenizer, so it works out of the box.
- **Text normalization before tokenizing:** Unicode forms, nukta, zero-width
  joiners, digits. NFC alone moved token counts by 0.2–1.2%.

### Closing

The most useful result in this post isn't the 24%. It's that the Indian
languages were never the problem with pruning. English was, and a token count
would have told me the opposite. The second most useful is the normalizer bug,
because it's the kind that ships. Both came from the same habit: **decide what
"broken" means before you change anything, and measure the thing that runs.**

---

## Appendix: reproduce it

Everything ran on one M5 Pro (64 GB) with [MLX](https://github.com/ml-explore/mlx)
and [mlx-lm](https://github.com/ml-explore/mlx-lm).

**All the code and results are in [indic-token-tax](https://github.com/akashicMarga/indic-token-tax)** (Apache-2.0). It has
every script below, pinned to the library versions these runs used; a manifest of
the exact model and dataset revisions; every result file; and `run_part1.sh`,
which runs this post's experiments in order. Without a GPU, `reproduce_tables.py`
and `make_figures.py` rebuild this post's tables and figures from the result files.

<details markdown="1">
<summary><strong>Scripts</strong> (click to expand)</summary>

| Script | What it does |
|---|---|
| `indic_tok_bench.py` | Tokens per word, tax vs English, script unification and akshara-break rate for any list of tokenizers on FLORES-200 |
| `spoken_tok_bench.py` | The same on the 15-utterance spoken / code-mixed probe set (12 languages × 4 registers) |
| `compare_vocabs.py` | Compares two tokenizer files token by token, id by id and merge by merge, and counts changed tokens by script (§1) |
| `prune_gemma_vocab.py --spoken` | Counts token usage on the deployment-like corpus, ranks, grows the vocabulary with substring closure, reports token inflation per size |
| `slice_gemma.py` | Slices the embedding table to the kept ids, remaps, and refuses to save unless the runtime tokenizer matches `tokenizer.json` and kept-id logits match the full model |
| `eval_suite.py` | The check suite: bits per byte, Belebele, ARC-Easy, HellaSwag, PIQA, MLX, float32 |
| `convert_mlx.sh`, `convert_mixed.py` | MLX conversions: bf16, 8-bit, 4-bit, and 4-bit with bf16 embeddings |
| `bench_speed.py` | Batch-1 decode speed, prefill speed, time to first token, peak memory |

</details>

---

## References

**Tokenizers and the token tax**

- [Language Model Tokenizers Introduce Unfairness Between Languages — Petrov et al., 2023](https://arxiv.org/abs/2305.15425)
- [Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models — Ahia et al., 2023](https://arxiv.org/abs/2305.13707)

**Evaluation data**

- [FLORES-200 (No Language Left Behind) — NLLB Team, 2022](https://arxiv.org/abs/2207.04672)
- [IndicVoices — Javed et al., 2024](https://arxiv.org/abs/2403.01926)
- [Belebele — Bandarkar et al., 2023](https://arxiv.org/abs/2308.16884)
- [ARC — Clark et al., 2018](https://arxiv.org/abs/1803.05457) · [HellaSwag — Zellers et al., 2019](https://arxiv.org/abs/1905.07830) · [PIQA — Bisk et al., 2019](https://arxiv.org/abs/1911.11641)
- [Dakshina — Roark et al., 2020](https://arxiv.org/abs/2007.01176) · [Aksharantar — Madhani et al., 2022](https://arxiv.org/abs/2205.03018)

**Models**

- [Gemma 3 Technical Report — Gemma Team, 2025](https://arxiv.org/abs/2503.19786)
- [Sarvam-1](https://huggingface.co/sarvamai/sarvam-1), [Sarvam-M](https://huggingface.co/sarvamai/sarvam-m), [Sarvam-30B](https://huggingface.co/sarvamai/sarvam-30b) on Hugging Face
- [Gnani Evon v3.3](https://huggingface.co/gnani/gnani-evon-v3.3-30B-A3B), [Nemotron-3-Nano](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16), [Gemma-4](https://huggingface.co/google/gemma-4-26b-a4b-it) on Hugging Face (tokenizer files compared in §1)

**Tools**

- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) — Apple
- [Hugging Face tokenizers](https://github.com/huggingface/tokenizers)
{% endraw %}
