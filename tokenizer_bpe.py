"""
BPE Tokenizer - Complete Implementation
Week 1 & 2: Core + Special Tokens + Save/Load

Author: AI Engineer Learning Journey
"""

from collections import Counter
import json
import os


# =============================================================================
# CORE FUNCTIONS (Week 1)
# =============================================================================

def get_stats(ids: list[int]) -> dict[tuple[int, int], int]:
    """
    Count frequency of adjacent pairs in the token list.

    KEY INSIGHT: This is the heart of BPE - finding which pairs occur most often.

    Example:
        [1, 2, 3, 1, 2] → {(1,2): 2, (2,3): 1, (3,1): 1}
    """
    pairs = Counter(zip(ids, ids[1:]))
    return dict(pairs)


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """
    Replace all occurrences of pair with new_id.

    KEY INSIGHT: After merging, skip the next element to avoid double-processing.

    Example:
        ids=[1, 2, 3, 1, 2], pair=(1,2), new_id=99 → [99, 3, 99]
    """
    result = []
    i = 0

    while i < len(ids):
        # Check if pair matches at position i
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            result.append(new_id)
            i += 2  # KEY: Skip the next element
        else:
            result.append(ids[i])
            i += 1

    return result


# =============================================================================
# BPE TOKENIZER CLASS (Week 2)
# =============================================================================

class BPETokenizer:
    """
    Complete BPE Tokenizer with special tokens support.

    KEY CONCEPTS:
    1. Base vocabulary: 256 bytes (0-255)
    2. Merges: Learned during training, added as tokens 256, 257, ...
    3. Special tokens: Added AFTER merges (like GPT-2's <|endoftext|> at 50256)

    Vocabulary structure:
        [0-255]           → Base bytes
        [256, 256+n]      → Learned merges
        [256+n+1, ...]    → Special tokens
    """

    def __init__(self, special_tokens: list[str] = None):
        """
        Initialize tokenizer.

        Args:
            special_tokens: List like ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
        """
        self.special_tokens = special_tokens or []
        self.merges = {}  # (id1, id2) → new_id
        self.vocab = {}   # id → bytes

        # Special token mappings
        self.special_token_to_id = {}
        self.id_to_special_token = {}

        # Initialize base vocabulary (256 bytes)
        self._init_base_vocab()

    def _init_base_vocab(self):
        """Initialize vocabulary with 256 base bytes."""
        self.vocab = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int, verbose: bool = False):
        """
        Train tokenizer on text with target vocabulary size.

        KEY FORMULA:
            vocab_size = 256 (base) + num_merges + num_special_tokens
            num_merges = vocab_size - 256 - num_special_tokens

        Args:
            text: Training text
            vocab_size: Target vocabulary size
            verbose: Print progress
        """
        # Calculate number of merges
        num_merges = vocab_size - 256 - len(self.special_tokens)

        if num_merges < 0:
            raise ValueError(f"vocab_size too small. Minimum: {256 + len(self.special_tokens)}")

        if verbose:
            print(f"Training BPE tokenizer...")
            print(f"  Target vocab size: {vocab_size}")
            print(f"  Base bytes: 256")
            print(f"  Merges to learn: {num_merges}")
            print(f"  Special tokens: {len(self.special_tokens)}")

        # Convert text to bytes
        ids = list(text.encode("utf-8"))

        # Reset vocab and merges
        self._init_base_vocab()
        self.merges = {}
        next_id = 256

        # Perform merges
        for i in range(num_merges):
            stats = get_stats(ids)

            if not stats:
                if verbose:
                    print(f"  Stopped early at merge {i} - no more pairs")
                break

            # Find most frequent pair
            pair = max(stats, key=stats.get)

            # Merge
            ids = merge(ids, pair, next_id)

            # Record
            self.merges[pair] = next_id
            self.vocab[next_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

            if verbose and (i + 1) % 100 == 0:
                token_str = self.vocab[next_id].decode('utf-8', errors='replace')
                print(f"  Merge {i+1}: {pair} → {next_id} ('{token_str}')")

            next_id += 1

        # Add special tokens AFTER all merges
        # KEY: Special tokens get IDs after the last merge
        for token in self.special_tokens:
            self.special_token_to_id[token] = next_id
            self.id_to_special_token[next_id] = token
            next_id += 1

        if verbose:
            print(f"  Final vocab size: {self.get_vocab_size()}")
            print(f"  Special token IDs: {self.special_token_to_id}")

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """
        Encode text to token IDs.

        KEY INSIGHT: Merges must be applied in ORDER (by new_id).
        A merge creating token 258 might depend on token 257 existing first.

        Args:
            text: Text to encode
            add_special_tokens: If True, add <BOS> at start, <EOS> at end

        Returns:
            List of token IDs
        """
        # Handle empty text
        if not text:
            if add_special_tokens and "<BOS>" in self.special_token_to_id and "<EOS>" in self.special_token_to_id:
                return [self.special_token_to_id["<BOS>"], self.special_token_to_id["<EOS>"]]
            return []

        # Convert to bytes
        ids = list(text.encode("utf-8"))

        # Apply merges in order (sorted by new_id = order learned)
        for pair, new_id in sorted(self.merges.items(), key=lambda x: x[1]):
            ids = merge(ids, pair, new_id)

        # Add special tokens if requested
        if add_special_tokens:
            if "<BOS>" in self.special_token_to_id:
                ids = [self.special_token_to_id["<BOS>"]] + ids
            if "<EOS>" in self.special_token_to_id:
                ids = ids + [self.special_token_to_id["<EOS>"]]

        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs back to text.

        Args:
            ids: List of token IDs
            skip_special_tokens: If True, don't include special tokens in output

        Returns:
            Decoded text
        """
        byte_chunks = []

        for id in ids:
            # Check if special token
            if id in self.id_to_special_token:
                if not skip_special_tokens:
                    # Add special token as its string representation
                    byte_chunks.append(self.id_to_special_token[id].encode('utf-8'))
            elif id in self.vocab:
                byte_chunks.append(self.vocab[id])
            else:
                # Unknown ID - shouldn't happen with proper training
                byte_chunks.append(b'?')

        # Concatenate and decode
        return b''.join(byte_chunks).decode('utf-8', errors='replace')

    def get_vocab_size(self) -> int:
        """Return total vocabulary size."""
        return len(self.vocab) + len(self.special_tokens)

    def get_token_string(self, id: int) -> str:
        """Get the string representation of a token ID."""
        if id in self.id_to_special_token:
            return self.id_to_special_token[id]
        elif id in self.vocab:
            return self.vocab[id].decode('utf-8', errors='replace')
        return f"<UNK:{id}>"

    def tokenize(self, text: str) -> list[str]:
        """
        Tokenize text and return token strings (not IDs).
        Useful for visualization.
        """
        ids = self.encode(text)
        return [self.get_token_string(id) for id in ids]

    # =========================================================================
    # SAVE / LOAD (Important for production)
    # =========================================================================

    def save(self, path: str):
        """
        Save tokenizer to directory.

        Creates:
            - merges.json: Merge rules
            - vocab.json: Vocabulary
            - config.json: Special tokens and metadata
        """
        os.makedirs(path, exist_ok=True)

        # Save merges (convert tuple keys to strings for JSON)
        merges_serializable = {f"{p[0]},{p[1]}": v for p, v in self.merges.items()}
        with open(os.path.join(path, "merges.json"), "w") as f:
            json.dump(merges_serializable, f, indent=2)

        # Save vocab (convert bytes to list of ints for JSON)
        vocab_serializable = {str(k): list(v) for k, v in self.vocab.items()}
        with open(os.path.join(path, "vocab.json"), "w") as f:
            json.dump(vocab_serializable, f, indent=2)

        # Save config
        config = {
            "special_tokens": self.special_tokens,
            "special_token_to_id": self.special_token_to_id,
            "vocab_size": self.get_vocab_size()
        }
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(config, f, indent=2)

        print(f"Tokenizer saved to {path}/")

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        """
        Load tokenizer from directory.

        Returns:
            Loaded BPETokenizer instance
        """
        # Load config
        with open(os.path.join(path, "config.json"), "r") as f:
            config = json.load(f)

        # Create tokenizer
        tokenizer = cls(special_tokens=config["special_tokens"])

        # Load merges
        with open(os.path.join(path, "merges.json"), "r") as f:
            merges_raw = json.load(f)
        tokenizer.merges = {
            tuple(map(int, k.split(","))): v
            for k, v in merges_raw.items()
        }

        # Load vocab
        with open(os.path.join(path, "vocab.json"), "r") as f:
            vocab_raw = json.load(f)
        tokenizer.vocab = {int(k): bytes(v) for k, v in vocab_raw.items()}

        # Restore special token mappings
        tokenizer.special_token_to_id = config["special_token_to_id"]
        tokenizer.id_to_special_token = {v: k for k, v in config["special_token_to_id"].items()}

        print(f"Tokenizer loaded from {path}/")
        return tokenizer


# =============================================================================
# STANDALONE FUNCTIONS (for backwards compatibility)
# =============================================================================

def train_bpe(text: str, num_merges: int) -> tuple[dict, dict]:
    """Train BPE and return (merges, vocab). For backwards compatibility."""
    ids = list(text.encode("utf-8"))
    vocab = {i: bytes([i]) for i in range(256)}
    merges = {}
    next_id = 256

    for _ in range(num_merges):
        stats = get_stats(ids)
        if not stats:
            break
        pair = max(stats, key=stats.get)
        ids = merge(ids, pair, next_id)
        merges[pair] = next_id
        vocab[next_id] = vocab[pair[0]] + vocab[pair[1]]
        next_id += 1

    return merges, vocab


def encode(text: str, merges: dict) -> list[int]:
    """Encode text using merges dict. For backwards compatibility."""
    ids = list(text.encode("utf-8"))
    for pair, new_id in sorted(merges.items(), key=lambda x: x[1]):
        ids = merge(ids, pair, new_id)
    return ids


def decode(ids: list[int], vocab: dict) -> str:
    """Decode IDs using vocab dict. For backwards compatibility."""
    return b''.join(vocab[i] for i in ids).decode('utf-8', errors='replace')


# =============================================================================
# TESTS
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("BPE TOKENIZER - COMPLETE TEST SUITE")
    print("=" * 60)

    # Test 1: Core functions
    print("\n[Test 1] Core functions (get_stats, merge)")
    test_ids = [1, 2, 3, 1, 2]
    stats = get_stats(test_ids)
    assert stats == {(1, 2): 2, (2, 3): 1, (3, 1): 1}, f"get_stats failed"
    merged = merge(test_ids, (1, 2), 99)
    assert merged == [99, 3, 99], f"merge failed"
    print("  ✓ get_stats and merge work correctly")

    # Test 2: BPETokenizer class
    print("\n[Test 2] BPETokenizer class")
    tokenizer = BPETokenizer(special_tokens=["<PAD>", "<UNK>", "<BOS>", "<EOS>"])
    tokenizer.train("low lower lowest", vocab_size=270, verbose=False)
    print(f"  Vocab size: {tokenizer.get_vocab_size()}")
    print(f"  Special tokens: {tokenizer.special_token_to_id}")

    # Test 3: Encode/Decode roundtrip
    print("\n[Test 3] Encode/Decode roundtrip")
    test_words = ["low", "lower", "lowest", "newer"]
    for word in test_words:
        encoded = tokenizer.encode(word)
        decoded = tokenizer.decode(encoded)
        status = "✓" if decoded == word else "✗"
        print(f"  {status} '{word}' → {encoded} → '{decoded}'")

    # Test 4: Special tokens
    print("\n[Test 4] Special tokens")
    encoded_with_special = tokenizer.encode("hello", add_special_tokens=True)
    decoded_with = tokenizer.decode(encoded_with_special, skip_special_tokens=False)
    decoded_without = tokenizer.decode(encoded_with_special, skip_special_tokens=True)
    print(f"  Encoded with special: {encoded_with_special}")
    print(f"  Decoded (keep special): '{decoded_with}'")
    print(f"  Decoded (skip special): '{decoded_without}'")

    # Test 5: Tokenize (get token strings)
    print("\n[Test 5] Tokenize (string tokens)")
    tokens = tokenizer.tokenize("lower")
    print(f"  'lower' → {tokens}")

    # Test 6: Save/Load
    print("\n[Test 6] Save/Load")
    tokenizer.save("./test_tokenizer")
    loaded = BPETokenizer.load("./test_tokenizer")

    # Verify loaded tokenizer works
    original_encoded = tokenizer.encode("test")
    loaded_encoded = loaded.encode("test")
    assert original_encoded == loaded_encoded, "Save/Load failed"
    print("  ✓ Save/Load works correctly")

    # Cleanup test files
    import shutil
    shutil.rmtree("./test_tokenizer")

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED!")
    print("=" * 60)
