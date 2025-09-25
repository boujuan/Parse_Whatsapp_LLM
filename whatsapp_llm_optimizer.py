#!/usr/bin/env python3
"""
WhatsApp Chat Parser and LLM Optimizer

This script intelligently parses WhatsApp chat exports and optimizes them for LLM consumption
with options for splitting and various optimization strategies.
"""

import re
import os
import sys
import json
import yaml
import argparse
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass
from pathlib import Path
import calendar

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    print("Warning: tiktoken not available. Install with: pip install tiktoken")


@dataclass
class Message:
    """Represents a parsed WhatsApp message."""
    timestamp: datetime
    sender: str
    content: str
    is_system: bool = False


@dataclass
class OptimizationStats:
    """Statistics about optimization results."""
    original_tokens: int
    optimized_tokens: int
    original_chars: int
    optimized_chars: int
    compression_ratio: float
    token_savings: float


class WhatsAppParser:
    """Parses WhatsApp chat export files."""

    # Common WhatsApp export patterns
    PATTERNS = [
        # DD/MM/YY, HH:MM AM/PM - Name: Message
        r'(\d{1,2}/\d{1,2}/\d{2,4}),\s+(\d{1,2}:\d{2})\s+(AM|PM)\s+-\s+([^:]+):\s*(.*)',
        # DD/MM/YYYY, HH:MM - Name: Message (24h format)
        r'(\d{1,2}/\d{1,2}/\d{2,4}),\s+(\d{1,2}:\d{2})\s+-\s+([^:]+):\s*(.*)',
        # [DD/MM/YY, HH:MM:SS AM/PM] Name: Message
        r'\[(\d{1,2}/\d{1,2}/\d{2,4}),\s+(\d{1,2}:\d{2}:\d{2})\s+(AM|PM)\]\s+([^:]+):\s*(.*)',
        # MM/DD/YY, HH:MM AM/PM - Name: Message (US format)
        r'(\d{1,2}/\d{1,2}/\d{2,4}),\s+(\d{1,2}:\d{2})\s+(AM|PM)\s+-\s+([^:]+):\s*(.*)',
    ]

    SYSTEM_PATTERNS = [
        r'.*joined using this group.*link',
        r'.*left',
        r'.*was added',
        r'.*was removed',
        r'.*changed the group name',
        r'.*changed the group description',
        r'.*changed their phone number',
        r'Messages and calls are end-to-end encrypted',
        r'.*created group.*',
    ]

    def __init__(self, encoding='utf-8', date_format='auto'):
        self.encoding = encoding
        self.date_format = date_format  # 'auto', 'US' (MM/DD/YY), 'EU' (DD/MM/YY)
        self.compiled_patterns = [re.compile(pattern, re.IGNORECASE) for pattern in self.PATTERNS]
        self.system_patterns = [re.compile(pattern, re.IGNORECASE) for pattern in self.SYSTEM_PATTERNS]

    def parse_file(self, file_path: str) -> List[Message]:
        """Parse a WhatsApp chat export file."""
        try:
            with open(file_path, 'r', encoding=self.encoding) as file:
                content = file.read()
        except UnicodeDecodeError:
            # Try different encodings
            for encoding in ['utf-8', 'latin-1', 'cp1252']:
                try:
                    with open(file_path, 'r', encoding=encoding) as file:
                        content = file.read()
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise ValueError(f"Could not decode file {file_path}")

        return self.parse_content(content)

    def parse_content(self, content: str) -> List[Message]:
        """Parse WhatsApp chat content."""
        lines = content.split('\n')
        messages = []
        current_message = None

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Try to match message pattern
            message_match = None
            for pattern in self.compiled_patterns:
                message_match = pattern.match(line)
                if message_match:
                    break

            if message_match:
                # Save previous message if exists
                if current_message:
                    messages.append(current_message)

                # Parse new message
                groups = message_match.groups()

                # Handle different pattern formats
                if len(groups) == 5:  # With AM/PM
                    date_str, time_str, ampm, sender, content = groups
                    timestamp = self._parse_datetime(date_str, time_str, ampm)
                elif len(groups) == 4:  # Without AM/PM or different format
                    if ':' in groups[2]:  # Time has seconds
                        date_str, time_str, ampm, sender, content = groups[0], groups[1], groups[2], groups[3], groups[4] if len(groups) > 4 else ''
                        timestamp = self._parse_datetime(date_str, time_str, ampm if ampm in ['AM', 'PM'] else None)
                    else:  # 24h format
                        date_str, time_str, sender, content = groups
                        timestamp = self._parse_datetime(date_str, time_str)

                is_system = any(pattern.match(content) for pattern in self.system_patterns)

                current_message = Message(
                    timestamp=timestamp,
                    sender=sender.strip(),
                    content=content.strip(),
                    is_system=is_system
                )
            else:
                # Continuation of previous message
                if current_message:
                    current_message.content += '\n' + line

        # Add last message
        if current_message:
            messages.append(current_message)

        return messages

    def _parse_datetime(self, date_str: str, time_str: str, ampm: Optional[str] = None) -> datetime:
        """Parse datetime from WhatsApp format."""
        # Handle different date formats
        date_parts = date_str.split('/')

        if len(date_parts) == 3:
            # Determine if it's DD/MM/YY or MM/DD/YY
            part1, part2, year_part = date_parts
            part1_int, part2_int = int(part1), int(part2)

            if self.date_format == 'EU':  # Force European DD/MM/YY
                day, month = part1_int, part2_int
            elif self.date_format == 'US':  # Force US MM/DD/YY
                month, day = part1_int, part2_int
            else:  # Auto-detect
                if part1_int > 12:  # Must be DD/MM/YY (day > 12)
                    day, month = part1_int, part2_int
                elif part2_int > 12:  # Must be MM/DD/YY (day > 12)
                    month, day = part1_int, part2_int
                else:  # Ambiguous case - DEFAULT TO US FORMAT (MM/DD/YY)
                    month, day = part1_int, part2_int

            # Handle 2-digit years
            year = int(year_part)
            if year < 50:
                year += 2000
            elif year < 100:
                year += 1900

            # Validate date parts
            if month < 1 or month > 12:
                # If month is invalid, try swapping
                if day >= 1 and day <= 12:
                    month, day = day, month
                else:
                    raise ValueError(f"Invalid month: {month}")

            if day < 1 or day > 31:
                raise ValueError(f"Invalid day: {day}")

        else:
            raise ValueError(f"Invalid date format: {date_str}")

        # Parse time
        time_parts = time_str.split(':')
        hour, minute = int(time_parts[0]), int(time_parts[1])
        second = int(time_parts[2]) if len(time_parts) > 2 else 0

        # Handle AM/PM
        if ampm:
            if ampm.upper() == 'PM' and hour != 12:
                hour += 12
            elif ampm.upper() == 'AM' and hour == 12:
                hour = 0

        return datetime(year, month, day, hour, minute, second)


class LLMOptimizer:
    """Optimizes parsed messages for LLM consumption."""

    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        self.model_name = model_name
        self.tokenizer = None

        if TIKTOKEN_AVAILABLE:
            try:
                self.tokenizer = tiktoken.encoding_for_model(model_name)
            except KeyError:
                self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        else:
            # Rough estimation: 1 token ≈ 4 characters
            return len(text) // 4

    def optimize_messages(self, messages: List[Message],
                         optimize_dates: bool = True,
                         optimize_names: bool = True,
                         remove_system: bool = True,
                         deduplicate: bool = True) -> Tuple[List[Message], Dict[str, str]]:
        """Apply various optimization strategies."""

        optimized_messages = messages.copy()
        name_mapping = {}

        # Remove system messages
        if remove_system:
            optimized_messages = [m for m in optimized_messages if not m.is_system]

        # Create name mapping
        if optimize_names:
            unique_senders = list(set(m.sender for m in optimized_messages if not m.is_system))
            name_mapping = {
                sender: chr(65 + i) if i < 26 else f"U{i-25}"
                for i, sender in enumerate(unique_senders)
            }

            # Apply name mapping
            for message in optimized_messages:
                if message.sender in name_mapping:
                    message.sender = name_mapping[message.sender]

        # Deduplicate consecutive identical messages
        if deduplicate:
            deduplicated = []
            prev_message = None
            for message in optimized_messages:
                if (prev_message is None or
                    message.content != prev_message.content or
                    message.sender != prev_message.sender):
                    deduplicated.append(message)
                prev_message = message
            optimized_messages = deduplicated

        return optimized_messages, name_mapping

    def format_optimized_text(self, messages: List[Message],
                            name_mapping: Dict[str, str],
                            compress_dates: bool = True) -> str:
        """Format optimized messages as text."""
        lines = []

        # Add name mapping legend
        if name_mapping:
            lines.append("# Participants:")
            for original, compressed in name_mapping.items():
                lines.append(f"# {compressed}: {original}")
            lines.append("")

        for message in messages:
            if compress_dates:
                # Compress timestamp: "21-11-20 00:22"
                date_str = message.timestamp.strftime("%y-%m-%d %H:%M")
            else:
                date_str = message.timestamp.strftime("%Y-%m-%d %H:%M:%S")

            lines.append(f"{date_str} {message.sender}: {message.content}")

        return '\n'.join(lines)

    def format_ultra_compact_text(self, messages: List[Message], name_mapping: Dict[str, str]) -> str:
        """Format messages in ultra-compact text format with temporal grouping."""
        lines = []

        # Add name mapping legend
        if name_mapping:
            legend = ", ".join([f"{compressed}: {original}" for original, compressed in name_mapping.items()])
            lines.append(f"# {legend}")
            lines.append("")

        # Group messages by date and time blocks
        current_date = None
        current_hour_min = None

        for message in messages:
            msg_date = message.timestamp.strftime("%y-%m-%d")
            msg_hour_min = message.timestamp.strftime("%H:%M")

            # New date block
            if msg_date != current_date:
                if current_date is not None:  # Not the first date
                    lines.append("")
                lines.append(f"[{msg_date}]")
                current_date = msg_date
                current_hour_min = None

            # New time or first message of date
            if msg_hour_min != current_hour_min:
                current_hour_min = msg_hour_min
                lines.append(f"{msg_hour_min} {message.sender}: {message.content}")
            else:
                # Same minute - just add sender and content
                lines.append(f"     {message.sender}: {message.content}")

        return '\n'.join(lines)

    def format_compact_yaml(self, messages: List[Message], name_mapping: Dict[str, str]) -> str:
        """Format messages as truly compressed YAML with temporal grouping."""
        # Group by date for better compression
        date_groups = {}

        for message in messages:
            date_key = message.timestamp.strftime("%y-%m-%d")
            if date_key not in date_groups:
                date_groups[date_key] = {}

            time_key = message.timestamp.strftime("%H:%M")
            if time_key not in date_groups[date_key]:
                date_groups[date_key][time_key] = []

            date_groups[date_key][time_key].append(f"{message.sender}: {message.content}")

        # Build final structure
        data = {}
        if name_mapping:
            data['participants'] = {v: k for k, v in name_mapping.items()}

        data.update(date_groups)

        return yaml.dump(data, default_flow_style=False, allow_unicode=True)

    def format_yaml(self, messages: List[Message], name_mapping: Dict[str, str]) -> str:
        """Format messages as YAML - now using compact version."""
        return self.format_compact_yaml(messages, name_mapping)

    def get_optimization_stats(self, original_text: str, optimized_text: str) -> OptimizationStats:
        """Calculate optimization statistics."""
        original_tokens = self.count_tokens(original_text)
        optimized_tokens = self.count_tokens(optimized_text)

        original_chars = len(original_text)
        optimized_chars = len(optimized_text)

        compression_ratio = optimized_chars / original_chars if original_chars > 0 else 0
        token_savings = (original_tokens - optimized_tokens) / original_tokens if original_tokens > 0 else 0

        return OptimizationStats(
            original_tokens=original_tokens,
            optimized_tokens=optimized_tokens,
            original_chars=original_chars,
            optimized_chars=optimized_chars,
            compression_ratio=compression_ratio,
            token_savings=token_savings
        )


class ChatSplitter:
    """Splits chat messages into smaller chunks based on various criteria."""

    def __init__(self, optimizer: LLMOptimizer):
        self.optimizer = optimizer

    def split_by_date(self, messages: List[Message], mode: str = 'day') -> Dict[str, List[Message]]:
        """Split messages by date periods."""
        splits = {}

        for message in messages:
            if mode == 'day':
                key = message.timestamp.strftime('%Y-%m-%d')
            elif mode == 'week':
                # Get Monday of the week
                monday = message.timestamp - timedelta(days=message.timestamp.weekday())
                key = monday.strftime('%Y-W%U')
            elif mode == 'month':
                key = message.timestamp.strftime('%Y-%m')
            else:
                raise ValueError(f"Invalid date mode: {mode}")

            if key not in splits:
                splits[key] = []
            splits[key].append(message)

        return splits

    def split_by_message_count(self, messages: List[Message], max_messages: int) -> List[List[Message]]:
        """Split messages into chunks with maximum message count."""
        chunks = []
        for i in range(0, len(messages), max_messages):
            chunks.append(messages[i:i + max_messages])
        return chunks

    def split_by_token_count(self, messages: List[Message], max_tokens: int,
                           name_mapping: Dict[str, str]) -> List[List[Message]]:
        """Split messages into chunks with maximum token count."""
        chunks = []
        current_chunk = []
        current_tokens = 0

        for message in messages:
            # Estimate tokens for this message
            message_text = f"{message.timestamp.strftime('%y-%m-%d %H:%M')} {message.sender}: {message.content}"
            message_tokens = self.optimizer.count_tokens(message_text)

            if current_tokens + message_tokens > max_tokens and current_chunk:
                chunks.append(current_chunk)
                current_chunk = [message]
                current_tokens = message_tokens
            else:
                current_chunk.append(message)
                current_tokens += message_tokens

        if current_chunk:
            chunks.append(current_chunk)

        return chunks


def process_single_file(input_path: str, output_dir: str, args) -> None:
    """Process a single WhatsApp chat file."""
    # Initialize components
    whatsapp_parser = WhatsAppParser(date_format=args.date_format)
    optimizer = LLMOptimizer()
    splitter = ChatSplitter(optimizer)

    print(f"Processing: {input_path}")
    messages = whatsapp_parser.parse_file(input_path)
    print(f"Parsed {len(messages)} messages")

    if not messages:
        print("No messages found in the file.")
        return

    # Create original text for comparison
    original_text = '\n'.join([
        f"{msg.timestamp} - {msg.sender}: {msg.content}" for msg in messages
    ])

    # Apply optimizations
    if not args.no_optimization:
        optimized_messages, name_mapping = optimizer.optimize_messages(
            messages,
            optimize_names=not args.no_name_compression,
            remove_system=not args.keep_system
        )
    else:
        optimized_messages, name_mapping = messages, {}

    # Format optimized content
    if args.format == 'yaml':
        optimized_content = optimizer.format_yaml(optimized_messages, name_mapping)
    elif args.format == 'compact':
        optimized_content = optimizer.format_ultra_compact_text(optimized_messages, name_mapping)
    elif args.format == 'json':
        data = {
            'participants': {v: k for k, v in name_mapping.items()},
            'messages': [
                {
                    'timestamp': msg.timestamp.isoformat(),
                    'sender': msg.sender,
                    'content': msg.content
                } for msg in optimized_messages
            ]
        }
        optimized_content = json.dumps(data, indent=2, ensure_ascii=False)
    else:  # text
        optimized_content = optimizer.format_optimized_text(
            optimized_messages, name_mapping,
            compress_dates=not args.no_date_compression
        )

    # Calculate and display statistics
    stats = optimizer.get_optimization_stats(original_text, optimized_content)

    print(f"=== Optimization Statistics for {Path(input_path).name} ===")
    print(f"Original: {stats.original_tokens:,} tokens, {stats.original_chars:,} characters")
    print(f"Optimized: {stats.optimized_tokens:,} tokens, {stats.optimized_chars:,} characters")
    print(f"Compression ratio: {stats.compression_ratio:.2%}")
    print(f"Token savings: {stats.token_savings:.2%}")
    print()

    if args.stats_only:
        return

    base_filename = Path(input_path).stem

    # Split if requested
    if args.split_by in ['day', 'week', 'month']:
        splits = splitter.split_by_date(optimized_messages, args.split_by)

        for date_key, chunk_messages in splits.items():
            if args.format == 'yaml':
                content = optimizer.format_yaml(chunk_messages, name_mapping)
                ext = 'yaml'
            elif args.format == 'compact':
                content = optimizer.format_ultra_compact_text(chunk_messages, name_mapping)
                ext = 'txt'
            elif args.format == 'json':
                data = {
                    'participants': {v: k for k, v in name_mapping.items()},
                    'messages': [
                        {
                            'timestamp': msg.timestamp.isoformat(),
                            'sender': msg.sender,
                            'content': msg.content
                        } for msg in chunk_messages
                    ]
                }
                content = json.dumps(data, indent=2, ensure_ascii=False)
                ext = 'json'
            else:
                content = optimizer.format_optimized_text(
                    chunk_messages, name_mapping,
                    compress_dates=not args.no_date_compression
                )
                ext = 'txt'

            filename = f"{base_filename}_{date_key}.{ext}"
            filepath = os.path.join(output_dir, filename)

            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)

            print(f"Saved: {filepath} ({len(chunk_messages)} messages)")

    elif args.split_by == 'messages':
        chunks = splitter.split_by_message_count(optimized_messages, args.max_messages)

        for i, chunk in enumerate(chunks):
            if args.format == 'yaml':
                content = optimizer.format_yaml(chunk, name_mapping)
                ext = 'yaml'
            elif args.format == 'compact':
                content = optimizer.format_ultra_compact_text(chunk, name_mapping)
                ext = 'txt'
            elif args.format == 'json':
                data = {
                    'participants': {v: k for k, v in name_mapping.items()},
                    'messages': [
                        {
                            'timestamp': msg.timestamp.isoformat(),
                            'sender': msg.sender,
                            'content': msg.content
                        } for msg in chunk
                    ]
                }
                content = json.dumps(data, indent=2, ensure_ascii=False)
                ext = 'json'
            else:
                content = optimizer.format_optimized_text(
                    chunk, name_mapping,
                    compress_dates=not args.no_date_compression
                )
                ext = 'txt'

            filename = f"{base_filename}_part{i+1:03d}.{ext}"
            filepath = os.path.join(output_dir, filename)

            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)

            print(f"Saved: {filepath} ({len(chunk)} messages)")

    elif args.split_by == 'tokens':
        chunks = splitter.split_by_token_count(optimized_messages, args.max_tokens, name_mapping)

        for i, chunk in enumerate(chunks):
            if args.format == 'yaml':
                content = optimizer.format_yaml(chunk, name_mapping)
                ext = 'yaml'
            elif args.format == 'compact':
                content = optimizer.format_ultra_compact_text(chunk, name_mapping)
                ext = 'txt'
            elif args.format == 'json':
                data = {
                    'participants': {v: k for k, v in name_mapping.items()},
                    'messages': [
                        {
                            'timestamp': msg.timestamp.isoformat(),
                            'sender': msg.sender,
                            'content': msg.content
                        } for msg in chunk
                    ]
                }
                content = json.dumps(data, indent=2, ensure_ascii=False)
                ext = 'json'
            else:
                content = optimizer.format_optimized_text(
                    chunk, name_mapping,
                    compress_dates=not args.no_date_compression
                )
                ext = 'txt'

            filename = f"{base_filename}_tokens{i+1:03d}.{ext}"
            filepath = os.path.join(output_dir, filename)

            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)

            chunk_tokens = optimizer.count_tokens(content)
            print(f"Saved: {filepath} ({len(chunk)} messages, ~{chunk_tokens} tokens)")

    else:
        # Single file output
        ext = args.format if args.format in ['yaml', 'json'] else 'txt'
        filename = f"{base_filename}_optimized.{ext}"
        filepath = os.path.join(output_dir, filename)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(optimized_content)

        print(f"Saved: {filepath}")


def main():
    parser = argparse.ArgumentParser(description='WhatsApp Chat Parser and LLM Optimizer')
    parser.add_argument('input_file', nargs='?', help='Input WhatsApp chat export file (optional if using Input/ directory)')
    parser.add_argument('-o', '--output', help='Output directory (default: ./Output)')
    parser.add_argument('--input-dir', default='./Input', help='Input directory to scan for chat files (default: ./Input)')
    parser.add_argument('--format', choices=['text', 'yaml', 'json', 'compact'], default='text',
                       help='Output format (compact = ultra-compressed text)')
    parser.add_argument('--split-by', choices=['day', 'week', 'month', 'messages', 'tokens'],
                       help='Split output files by criteria')
    parser.add_argument('--max-messages', type=int, default=1000,
                       help='Maximum messages per file when splitting by messages')
    parser.add_argument('--max-tokens', type=int, default=4000,
                       help='Maximum tokens per file when splitting by tokens')
    parser.add_argument('--no-optimization', action='store_true',
                       help='Disable all optimizations')
    parser.add_argument('--keep-system', action='store_true',
                       help='Keep system messages')
    parser.add_argument('--no-name-compression', action='store_true',
                       help='Disable name compression')
    parser.add_argument('--no-date-compression', action='store_true',
                       help='Disable date compression')
    parser.add_argument('--stats-only', action='store_true',
                       help='Only show optimization statistics')
    parser.add_argument('--date-format', choices=['auto', 'US', 'EU'], default='auto',
                       help='Date format interpretation: auto (detect), US (MM/DD/YY), EU (DD/MM/YY)')

    args = parser.parse_args()

    # Set default output directory
    output_dir = args.output or './Output'
    os.makedirs(output_dir, exist_ok=True)

    # Determine input files
    input_files = []

    if args.input_file:
        # Single file mode
        if not os.path.exists(args.input_file):
            print(f"Error: Input file '{args.input_file}' not found.")
            sys.exit(1)
        input_files = [args.input_file]
    else:
        # Directory mode - scan Input directory
        input_dir = args.input_dir
        if not os.path.exists(input_dir):
            print(f"Error: Input directory '{input_dir}' not found.")
            print("Please create the Input directory and place your WhatsApp chat export files there,")
            print("or specify a specific file with: python whatsapp_llm_optimizer.py <filename>")
            sys.exit(1)

        # Find all text files in Input directory
        for file_path in Path(input_dir).glob('*'):
            if file_path.is_file() and file_path.suffix.lower() in ['.txt', '.text', '.chat']:
                input_files.append(str(file_path))

        if not input_files:
            print(f"No chat files found in '{input_dir}' directory.")
            print("Supported file extensions: .txt, .text, .chat")
            sys.exit(1)

    print(f"Found {len(input_files)} file(s) to process")
    print(f"Output directory: {output_dir}")
    print("=" * 50)

    # Process each file
    for input_file in input_files:
        try:
            process_single_file(input_file, output_dir, args)
        except Exception as e:
            print(f"Error processing {input_file}: {e}")
            continue

    print("=" * 50)
    print("Processing complete!")


if __name__ == '__main__':
    main()