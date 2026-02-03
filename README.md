# BPE Tokenizer from Scratch

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://bpe-tokenizer-from-scratch-fdmp2rvpl2jxo7jdvwat9w.streamlit.app/)

A complete Byte Pair Encoding (BPE) tokenizer implementation built from first principles to deeply understand how LLM tokenization works.

**🚀 [Live Demo](https://bpe-tokenizer-from-scratch-fdmp2rvpl2jxo7jdvwat9w.streamlit.app/)**

## Why This Project?

Before using libraries like `tiktoken` or HuggingFace `tokenizers`, I wanted to understand **every detail** of how tokenization works:

- Why do we tokenize text?
- Why BPE over word-level or character-level?
- Why do LLMs use bytes (UTF-8) as the base?
- How does GPT-2 get its vocabulary of 50,257 tokens?

## What's Included

| File | Description |
|------|-------------|
| `tokenizer_bpe.py` | Complete BPE implementation with special tokens & save/load |
| `Week1_Learn_Tokenization.ipynb` | Learn concepts with hand-traced examples |
| `Week2_Comparison.ipynb` | Compare our tokenizer vs tiktoken (GPT-2) |
| `app.py` | Streamlit visualization app |

## Quick Start

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/bpe-tokenizer-from-scratch.git
cd bpe-tokenizer-from-scratch

# Install dependencies
pip install -r requirements.txt

# Run tests
python tokenizer_bpe.py

# Run Streamlit app
streamlit run app.py
```

## Usage

```python
from tokenizer_bpe import BPETokenizer

# Create tokenizer with special tokens
tokenizer = BPETokenizer(special_tokens=["<PAD>", "<UNK>", "<BOS>", "<EOS>"])

# Train on text
tokenizer.train("your training text here", vocab_size=500)

# Encode
ids = tokenizer.encode("Hello world")
print(ids)  # [token_ids...]

# Decode
text = tokenizer.decode(ids)
print(text)  # "Hello world"

# Save/Load
tokenizer.save("./my_tokenizer")
loaded = BPETokenizer.load("./my_tokenizer")
```

## Key Learnings

### GPT-2 Vocabulary Breakdown
```
50,257 = 256 (base bytes) + 50,000 (merges) + 1 (<|endoftext|>)
```

### Why Bytes?
- Only 256 possible values (0-255)
- Any Unicode character → UTF-8 bytes
- No OOV (out-of-vocabulary) problem ever!

### Algorithm Comparison
| Algorithm | Strategy | Used By |
|-----------|----------|---------|
| BPE | Frequency-based merging | GPT-2, GPT-4, LLaMA |
| WordPiece | Likelihood-based merging | BERT |
| Unigram | Probabilistic pruning | T5, XLNet |

## Comparison with Tiktoken

After training on a book corpus:

| Text Type | Our Tokenizer | GPT-2 (tiktoken) |
|-----------|---------------|------------------|
| English | More tokens | Fewer tokens |
| Hindi | Many tokens | Many tokens |
| Code | Byte-level | Regex pre-split |
| Emoji | 4 tokens each | 4 tokens each |

**Key insight:** GPT-2 has 100x larger vocabulary trained on massive web data, so it's more efficient.

## Project Structure

```
.
├── tokenizer_bpe.py              # Core implementation
├── Week1_Learn_Tokenization.ipynb # Learning notebook
├── Week2_Comparison.ipynb         # Comparison with tiktoken
├── app.py                         # Streamlit visualization
├── requirements.txt               # Dependencies
└── README.md
```

## What I Learned

1. **Tokenization is crucial** - It directly impacts model cost, context length, and capabilities
2. **English is privileged** - Non-English text uses 3-10x more tokens
3. **Numbers are broken** - Inconsistent tokenization hurts math abilities
4. **Building from scratch** - Best way to truly understand

## Resources

- [Andrej Karpathy's Tokenizer Video](https://youtu.be/zduSFxRajkE)
- [Vizuara - Building LLMs from Scratch Playlist](https://www.youtube.com/playlist?list=PLPTV0NXA_ZSgsLAr8YCgCwhPIJNNtexWu)
- [HuggingFace Tokenizers Guide](https://huggingface.co/docs/tokenizers/)

## Author

Built as part of my AI Engineer learning journey.

**Principle:** Build from scratch first, use libraries after understanding.

---

⭐ Star this repo if it helped you understand tokenization!
