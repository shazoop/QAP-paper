# Corpus provenance

The natural-text records retain document or book IDs, split assignments, token offsets, and scored prefixes where applicable. Personal names appearing inside a corpus passage, model label, or historical factual prompt can be part of the measurement.

| Corpus | Acquisition and checksum | Use in these experiments |
|---|---|---|
| Brown Corpus, W. N. Francis and H. Kučera | [NLTK Brown](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/brown.zip), SHA-256 `9b275f9b3b95d7bd66ccfb7cd259f445a13bbe5d1f4107aba09fd3e8364bafa6` | Training, discovery, test windows, and feature interpretation. The retained rows include detagged passage text and token-aligned examples. |
| Project Gutenberg Selections, distributed by NLTK | [NLTK Gutenberg](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip), SHA-256 `2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611` | Held-out book windows for the indefinite-article case. The book lists and split rules are in the released case lock and retry collection script. |

The Brown archive's notice permits redistribution. NLTK describes the use as noncommercial. Retained excerpts and derived records carry these source conditions. [Archive notice](data_notices/brown.txt) · [NLTK package metadata](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/brown.xml)

The NLTK Gutenberg package is identified as public domain. Its source notice credits the authors and describes header removal. Project Gutenberg discusses quotations and the jurisdictional scope of its permissions. The artifact retains scored excerpts. Obtain the complete archive separately for a new screen. [Archive notice](data_notices/gutenberg.txt) · [NLTK metadata](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.xml) · [Project Gutenberg permissions](https://www.gutenberg.org/policy/permission.html)
