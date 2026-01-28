"""
Tokenizer Visualization App - Streamlit

Run: streamlit run app.py

Features:
1. Tokenize any text with your BPE tokenizer
2. Compare with tiktoken (GPT-2)
3. Visualize tokens with colors
4. See multilingual comparison
5. Explore vocabulary
"""

import streamlit as st
import tiktoken
from tokenizer_bpe import BPETokenizer
import os

# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="BPE Tokenizer Visualizer",
    page_icon="🔤",
    layout="wide"
)

# =============================================================================
# LOAD TOKENIZERS
# =============================================================================

@st.cache_resource
def load_tokenizers():
    """Load both tokenizers (cached)."""
    # Load our tokenizer
    if os.path.exists("./my_trained_tokenizer"):
        our_tokenizer = BPETokenizer.load("./my_trained_tokenizer")
    else:
        # Train a small one if saved version doesn't exist
        our_tokenizer = BPETokenizer(special_tokens=["<PAD>", "<UNK>", "<BOS>", "<EOS>"])
        our_tokenizer.train("low lower lowest " * 100, vocab_size=300, verbose=False)

    # Load tiktoken
    gpt2 = tiktoken.get_encoding("gpt2")

    return our_tokenizer, gpt2

our_tokenizer, gpt2_tokenizer = load_tokenizers()

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def colorize_tokens(tokens: list[str]) -> str:
    """Generate HTML with colored tokens."""
    colors = [
        "#FFB3BA", "#BAFFC9", "#BAE1FF", "#FFFFBA",
        "#FFD9BA", "#E8BAFF", "#BAFFF6", "#FFC8BA"
    ]

    html_parts = []
    for i, token in enumerate(tokens):
        color = colors[i % len(colors)]
        # Escape special characters and handle whitespace
        display_token = token.replace(" ", "·").replace("\n", "↵").replace("\t", "→")
        if display_token == "":
            display_token = "∅"
        html_parts.append(
            f'<span style="background-color: {color}; padding: 2px 6px; '
            f'margin: 2px; border-radius: 4px; font-family: monospace;">'
            f'{display_token}</span>'
        )

    return " ".join(html_parts)

# =============================================================================
# SIDEBAR
# =============================================================================

st.sidebar.title("🔤 BPE Tokenizer")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["🎯 Tokenize Text", "⚖️ Compare Tokenizers", "🌍 Multilingual Test", "📚 Vocabulary Explorer"]
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"""
**Our Tokenizer**
- Vocab: {our_tokenizer.get_vocab_size()}
- Merges: {len(our_tokenizer.merges)}

**GPT-2 (tiktoken)**
- Vocab: {gpt2_tokenizer.n_vocab}
""")

# =============================================================================
# PAGE 1: TOKENIZE TEXT
# =============================================================================

if page == "🎯 Tokenize Text":
    st.title("🎯 Tokenize Text")
    st.markdown("Enter text below to see how it tokenizes.")

    # Input
    text = st.text_area(
        "Enter text:",
        value="Hello, world! How are you today?",
        height=100
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Our BPE Tokenizer")
        if text:
            tokens = our_tokenizer.tokenize(text)
            ids = our_tokenizer.encode(text)

            st.markdown(f"**Token count:** {len(tokens)}")
            st.markdown("**Tokens:**")
            st.markdown(colorize_tokens(tokens), unsafe_allow_html=True)
            st.markdown(f"**Token IDs:** `{ids}`")

    with col2:
        st.subheader("GPT-2 (tiktoken)")
        if text:
            ids = gpt2_tokenizer.encode(text)
            tokens = [gpt2_tokenizer.decode([id]) for id in ids]

            st.markdown(f"**Token count:** {len(tokens)}")
            st.markdown("**Tokens:**")
            st.markdown(colorize_tokens(tokens), unsafe_allow_html=True)
            st.markdown(f"**Token IDs:** `{ids}`")

    # Key insight
    if text:
        our_count = len(our_tokenizer.encode(text))
        gpt2_count = len(gpt2_tokenizer.encode(text))

        st.markdown("---")
        st.markdown(f"""
        ### 📊 Comparison
        - **Our tokenizer:** {our_count} tokens
        - **GPT-2:** {gpt2_count} tokens
        - **Ratio:** Our tokenizer uses {our_count/gpt2_count:.2f}x more tokens

        *GPT-2 has 100x larger vocabulary, so it represents text more efficiently.*
        """)

# =============================================================================
# PAGE 2: COMPARE TOKENIZERS
# =============================================================================

elif page == "⚖️ Compare Tokenizers":
    st.title("⚖️ Compare Tokenizers")

    st.markdown("""
    Test different types of text to see how tokenization differs.
    """)

    # Preset examples
    examples = {
        "Simple English": "Hello world",
        "Punctuation": "Hello, world! What's up?",
        "Numbers": "2 + 2 = 4",
        "Code": "def hello():\n    print('Hi')",
        "Hindi": "नमस्ते दुनिया",
        "Chinese": "你好世界",
        "Emoji": "Hello 👋🎉",
        "Mixed": "Hello 你好 👋 123"
    }

    selected = st.selectbox("Choose example:", list(examples.keys()))
    text = st.text_input("Or enter custom text:", value=examples[selected])

    if text:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Our BPE")
            tokens = our_tokenizer.tokenize(text)
            st.markdown(f"**{len(tokens)} tokens**")
            st.markdown(colorize_tokens(tokens), unsafe_allow_html=True)

        with col2:
            st.subheader("GPT-2")
            ids = gpt2_tokenizer.encode(text)
            tokens = [gpt2_tokenizer.decode([id]) for id in ids]
            st.markdown(f"**{len(tokens)} tokens**")
            st.markdown(colorize_tokens(tokens), unsafe_allow_html=True)

        # Show byte breakdown for educational purposes
        st.markdown("---")
        st.markdown("### 🔬 Under the Hood: UTF-8 Bytes")
        utf8_bytes = list(text.encode('utf-8'))
        st.code(f"Text: {repr(text)}\nUTF-8 bytes: {utf8_bytes}\nByte count: {len(utf8_bytes)}")

# =============================================================================
# PAGE 3: MULTILINGUAL TEST
# =============================================================================

elif page == "🌍 Multilingual Test":
    st.title("🌍 Multilingual Tokenization")

    st.markdown("""
    ### Key Insight: English is Privileged!

    Tokenizers trained on English use fewer tokens for English text.
    Other languages pay a "token tax".
    """)

    languages = [
        ("English", "hello", "Hello, how are you?"),
        ("Hindi", "नमस्ते", "नमस्ते, आप कैसे हैं?"),
        ("Chinese", "你好", "你好，你好吗？"),
        ("Japanese", "こんにちは", "こんにちは、お元気ですか？"),
        ("Korean", "안녕하세요", "안녕하세요, 어떻게 지내세요?"),
        ("Arabic", "مرحبا", "مرحبا، كيف حالك؟"),
        ("Russian", "Привет", "Привет, как дела?"),
        ("Thai", "สวัสดี", "สวัสดี สบายดีไหม?"),
    ]

    # Table
    st.markdown("### Token Count Comparison")

    data = []
    for lang, short, long in languages:
        gpt2_short = len(gpt2_tokenizer.encode(short))
        gpt2_long = len(gpt2_tokenizer.encode(long))
        our_short = len(our_tokenizer.encode(short))
        data.append({
            "Language": lang,
            "Word": short,
            "GPT-2 (word)": gpt2_short,
            "GPT-2 (sentence)": gpt2_long,
            "Our BPE (word)": our_short,
        })

    st.table(data)

    # Visualization
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    langs = [d["Language"] for d in data]
    counts = [d["GPT-2 (word)"] for d in data]

    colors = ['green' if c == 1 else 'orange' if c < 5 else 'red' for c in counts]
    bars = ax.bar(langs, counts, color=colors)

    ax.set_ylabel('Token Count')
    ax.set_title('Tokens needed for "Hello" in different languages (GPT-2)')
    ax.axhline(y=1, color='green', linestyle='--', label='English baseline')

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                str(count), ha='center')

    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("""
    ### 💡 Real-World Impact

    - **API Cost**: Non-English users pay 3-10x more per message
    - **Context Limit**: Hindi text fills up context 5x faster than English
    - **Quality**: Less "budget" for actual content
    """)

# =============================================================================
# PAGE 4: VOCABULARY EXPLORER
# =============================================================================

elif page == "📚 Vocabulary Explorer":
    st.title("📚 Vocabulary Explorer")

    st.markdown(f"""
    ### Our Tokenizer Vocabulary

    - **Total vocab size:** {our_tokenizer.get_vocab_size()}
    - **Base bytes:** 256
    - **Learned merges:** {len(our_tokenizer.merges)}
    - **Special tokens:** {len(our_tokenizer.special_tokens)}
    """)

    # Show special tokens
    st.subheader("Special Tokens")
    for token, id in our_tokenizer.special_token_to_id.items():
        st.markdown(f"- `{token}` → ID {id}")

    # Show some learned merges
    st.subheader("Sample Learned Merges")
    st.markdown("These are pairs that were merged during training:")

    merges_list = list(our_tokenizer.merges.items())[:20]
    for (pair, new_id) in merges_list:
        token_str = our_tokenizer.get_token_string(new_id)
        st.markdown(f"- {pair} → `{token_str}` (ID {new_id})")

    # Search vocabulary
    st.subheader("Search Vocabulary")
    search = st.text_input("Search for a token:")

    if search:
        found = []
        for id, bytes_val in our_tokenizer.vocab.items():
            try:
                token_str = bytes_val.decode('utf-8')
                if search.lower() in token_str.lower():
                    found.append((id, token_str))
            except:
                pass

        if found:
            st.markdown(f"Found {len(found)} matches:")
            for id, token in found[:20]:
                st.markdown(f"- ID {id}: `{token}`")
        else:
            st.markdown("No matches found.")

# =============================================================================
# FOOTER
# =============================================================================

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Built from scratch** as part of AI Engineer learning journey.

Week 1-2: Tokenization
""")
