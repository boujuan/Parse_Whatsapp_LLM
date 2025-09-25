# WhatsApp Chat Parser and LLM Optimizer

A Python tool that intelligently parses WhatsApp chat exports and optimizes them for Large Language Model (LLM) consumption with advanced compression techniques and flexible splitting options.

## Purpose

Transform WhatsApp chat exports into token-efficient, LLM-ready formats by:
- **Reducing token count** by 30-60% through smart compression
- **Optimizing format** for LLM context windows
- **Splitting large chats** into manageable chunks
- **Multiple output formats** (text, YAML, JSON)

## Repository Structure

```
Parse_Whatsapp_LLM/
├── whatsapp_llm_optimizer.py    # Main script
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── sample_chat.txt             # Example WhatsApp export
├── Input/                      # Place your .txt exports here
└── Output/                     # Optimized files appear here
```

## Installation

1. **Create environment:**
   ```bash
   mamba create -n whatsapp-llm python=3.12
   mamba activate whatsapp-llm
   ```

2. **Install dependencies:**
   ```bash
   mamba install pyyaml
   pip install tiktoken
   ```

## Usage

### Basic Usage
Place WhatsApp exports (`.txt` files) in the `Input/` directory and run:
```bash
python3 whatsapp_llm_optimizer.py
```
Optimized files will appear in `Output/`.

### Advanced Options

**Output formats:**
```bash
python3 whatsapp_llm_optimizer.py --format compact # Ultra-compressed text (recommended)
python3 whatsapp_llm_optimizer.py --format yaml    # YAML format
python3 whatsapp_llm_optimizer.py --format json    # JSON format
```

**Splitting options:**
```bash
# For LLM context windows
python3 whatsapp_llm_optimizer.py --split-by tokens --max-tokens 4000

# By time periods
python3 whatsapp_llm_optimizer.py --split-by day
python3 whatsapp_llm_optimizer.py --split-by week
python3 whatsapp_llm_optimizer.py --split-by month

# By message count
python3 whatsapp_llm_optimizer.py --split-by messages --max-messages 500
```

**Statistics only:**
```bash
python3 whatsapp_llm_optimizer.py --stats-only
```

**Process single file:**
```bash
python3 whatsapp_llm_optimizer.py path/to/chat.txt
```

### Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `input_file` | Specific file to process (optional) | Scans `Input/` directory |
| `-o, --output` | Output directory | `./Output` |
| `--format` | Output format: `text`, `compact`, `yaml`, `json` | `text` |
| `--split-by` | Split by: `day`, `week`, `month`, `messages`, `tokens` | None |
| `--max-messages` | Messages per file when splitting by messages | 1000 |
| `--max-tokens` | Tokens per file when splitting by tokens | 4000 |
| `--date-format` | Date interpretation: `auto`, `US` (M/DD/YY), `EU` (DD/MM/YY) | `auto` |
| `--stats-only` | Show statistics without creating files | False |
| `--keep-system` | Keep system messages (joins, leaves, etc.) | False |
| `--no-name-compression` | Disable name mapping (Alice → A) | False |
| `--no-date-compression` | Disable date shortening | False |
| `--no-optimization` | Disable all optimizations | False |

## Optimization Features

**Name compression:** `Alice Johnson` → `A` (with legend)
**Date compression:** `2021-11-20 12:22:00` → `21-11-20 12:22`
**Temporal grouping:** Groups messages by date and time blocks
**System message removal:** Filters out join/leave notifications
**Deduplication:** Removes consecutive identical messages

**Compact format example:**
```
# A: Alice Johnson, B: Bob Smith

[25-01-15]
08:15 A: Good morning!
      B: Morning! Ready for work?
08:16 A: Always! Coffee first though
```

**Example results:**
- Original: 791,675 tokens, 2,086,368 characters
- Optimized (compact): 440,552 tokens, 1,421,492 characters
- **44% token reduction, 68% size compression**

## Supported WhatsApp Formats

The parser handles common WhatsApp export formats and defaults to US date format:
- `M/DD/YY, HH:MM AM/PM - Name: Message` (US format, default)
- `MM/DD/YY, HH:MM AM/PM - Name: Message`
- `DD/MM/YY, HH:MM AM/PM - Name: Message` (European format)
- `M/DD/YY, HH:MM - Name: Message` (24-hour format)
- `[M/DD/YY, HH:MM:SS AM/PM] Name: Message`

**Date format handling:**
- Automatically detects when day > 12 (unambiguous)
- Defaults to US format (MM/DD/YY) for ambiguous cases
- Use `--date-format EU` to force European interpretation