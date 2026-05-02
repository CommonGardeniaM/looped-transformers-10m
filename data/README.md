# Local Data

`scripts/train_tiny_stories.py` stores the TinyStories dataset here by default:

```text
data/tiny_stories
```

Hugging Face dataset downloads use the default cache location from `datasets`.

Tokenized and fixed-length grouped language-modeling datasets are stored under:

```text
data/tiny_stories_lm
```

The locally trained TinyStories tokenizer is stored under:

```text
data/tiny_stories_tokenizer
```

These directories are generated artifacts and are not tracked in Git.
