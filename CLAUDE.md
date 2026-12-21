# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A personal technical blog (`AkashicMarga`) built with **Jekyll 4.3** on the `minima` theme, deployed via GitHub Pages from the `main` branch. Posts are long-form deep dives into ML systems topics (AI compilers, GPU kernels, speech codecs, speech LMs). Some posts embed custom **Manim**-rendered animations.

## Commands

Requires Homebrew Ruby (4.x) on PATH — macOS system Ruby 2.6 lacks the Bundler 4.0.10 pinned in `Gemfile.lock` and fails with `Could not find 'bundler' (4.0.10)`:
`export PATH="/opt/homebrew/opt/ruby/bin:/opt/homebrew/lib/ruby/gems/4.0.0/bin:$PATH"`

```bash
bundle install                 # install Ruby gem dependencies (first time)
bundle exec jekyll serve --drafts   # also render _drafts/ (Part 4 lives there)
bundle exec jekyll serve       # local dev server with live reload at localhost:4000
bundle exec jekyll serve --future   # include posts dated in the future (config sets future:true already)
bundle exec jekyll build       # build static site into _site/
```

Animation pipeline (Python + Manim + ffmpeg, only when a post needs new animations):

```bash
cd assets/animations
manim -ql <script>.py <SceneClassName>   # render an MP4 (low quality / 480p15)
./convert_to_gif.sh                      # convert all rendered MP4s -> optimized GIFs in assets/images/codec-animations/
```

## Architecture & conventions

- **Content lives in `_posts/`.** Each post is a Markdown file named `YYYY-MM-DD-Title-With-Dashes.md` with YAML front matter (`layout: post`, `title`, `date`, `categories`, `author`, `description`). Posts default to tag `Other` unless tags are set (see `_config.yml` `defaults`). `archive.md` auto-groups all posts by tag.

- **Theme is `minima` (a gem), overridden locally.** Only the files that diverge from the gem are present here: `_layouts/` (`home.html`, `post.html`) and `_includes/` (`head.html`, `header.html`, `navlinks.html`, `sharelinks.html`, `comments.html`, `bitrate_calculator.html`). To change site-wide markup/head, edit these overrides — the rest of the theme comes from the installed gem.

- **`_includes/head.html`** wires in the cross-cutting front-end behavior: an inline script that sets the reading mode before paint, Google Fonts (Source Serif 4, Inter, JetBrains Mono), `css/reading.css`, highlight.js for code blocks, `js/reading.js`, and MathJax 3 (LaTeX math via `$...$`/`$$...$$`). Kramdown's own syntax highlighter is disabled in `_config.yml` in favor of highlight.js.

- **Interactive widgets** are HTML+inline-JS includes (e.g. `bitrate_calculator.html`). Embed in a post with `{% include bitrate_calculator.html %}`. They use hardcoded GitHub-dark color values, so they stay dark in every reading mode.

- **Reading design ("sepia paper").** `css/reading.css` holds all site styling on top of minima: CSS variables for three reading modes (`sepia` default, `paper`, `night`) keyed on `html[data-mode]`, a ~42rem text column, and wide blocks (code, figures, tables) that break out to ~60rem. `js/reading.js` handles the mode switch (saved in localStorage `reading-mode`; follows the OS dark setting until the reader picks), wraps tables so they scroll, builds the sticky "On this page" list on wide screens, the reading progress bar, copy-link, and loads comments.

- **Comments (Giscus).** Settings live under `giscus:` in `_config.yml`. Comments stay hidden until `category_id` is filled in, which needs GitHub Discussions turned on and the giscus app installed on the repo. Set `comments: false` in a post's front matter to hide them on that post. `css/giscus-sepia.css` is the custom comment theme for sepia mode; paper and night use giscus's own light and dark_dimmed themes.

- **Animations: source-to-asset flow.** `assets/animations/*.py` are Manim `Scene` scripts. Rendering with Manim produces intermediates under `assets/animations/media/` (gitignored). `convert_to_gif.sh` then renders the final GIFs into `assets/images/codec-animations/`, which posts reference via standard Markdown image syntax. The `SCENES` array in `convert_to_gif.sh` is the authoritative `slug:ClassName` mapping — keep it in sync when adding/renaming a scene. Note this script hardcodes absolute paths under `/Users/akashsingh/...`.

- **`_site/` is build output** and is gitignored along with `.jekyll-cache/`, `assets/animations/media/`, and `.claude/`.

## Deployment

GitHub Pages builds from `main` on push. There is no separate CI/test step — a clean `bundle exec jekyll build` is the verification. Publishing = committing a post to `main`.
