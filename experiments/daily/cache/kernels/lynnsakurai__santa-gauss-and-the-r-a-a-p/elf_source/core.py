"""Exact-integer, register-aware arithmetic program construction (stdlib only)."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
import io
import json
from pathlib import Path
import random
import time
import zipfile

MAX_STEPS = 4096
MAX_BYTES = 131072


@dataclass(frozen=True)
class Puzzle:
    id: str
    starting_values: tuple[int, ...]
    targets: tuple[int, ...]
    value_limit: int
    registers: int = 48


def parse_puzzles(stream):
    result = []
    for row in csv.DictReader(stream):
        p = Puzzle(row['id'], tuple(json.loads(row['starting_values'])),
                   tuple(json.loads(row['targets'])), int(row['value_limit']), int(row['registers']))
        if p.registers != 48 or not 1 <= len(p.starting_values) <= p.registers:
            raise ValueError('Unsupported register configuration: ' + p.id)
        if not p.targets or any(type(v) is not int or not 1 <= v <= p.value_limit
                                for v in p.starting_values + p.targets):
            raise ValueError('Invalid puzzle values: ' + p.id)
        result.append(p)
    if len({p.id for p in result}) != len(result):
        raise ValueError('Duplicate puzzle IDs')
    return result


def read_data(path, practice=False):
    path = Path(path)
    name = 'practice_puzzles.csv' if practice else 'puzzles.csv'
    if path.is_dir():
        with (path / name).open(encoding='utf-8-sig', newline='') as stream:
            puzzles = parse_puzzles(stream)
        sample_path = path / 'sample_submission.csv'
        sample = read_submission(sample_path) if sample_path.exists() and not practice else {}
    else:
        with zipfile.ZipFile(path) as archive:
            with io.TextIOWrapper(archive.open(name), encoding='utf-8-sig', newline='') as stream:
                puzzles = parse_puzzles(stream)
            sample = {}
            if not practice and 'sample_submission.csv' in archive.namelist():
                with io.TextIOWrapper(archive.open('sample_submission.csv'), encoding='utf-8-sig', newline='') as stream:
                    sample = parse_submission(stream)
    return puzzles, sample


def encode(program):
    return json.dumps(program, separators=(',', ':'), ensure_ascii=True)


def validate_program(puzzle, program, serialized=None):
    """Independent strict replay. Initial values occupy the first k registers."""
    if type(program) is not list or len(program) > MAX_STEPS:
        raise ValueError(f'{puzzle.id}: program type/length')
    if serialized is None:
        serialized = encode(program)
    if len(serialized.encode('utf-8')) > MAX_BYTES:
        raise ValueError(f'{puzzle.id}: program byte limit')
    registers = list(puzzle.starting_values) + [None] * (puzzle.registers - len(puzzle.starting_values))
    covered = set(puzzle.targets).intersection(puzzle.starting_values)
    targets = set(puzzle.targets)
    for step, instruction in enumerate(program):
        if type(instruction) is not list or len(instruction) != 4:
            raise ValueError(f'{puzzle.id} step {step}: malformed instruction')
        op, i, j, dst = instruction
        if type(op) is not str or op not in ('+', '-', '*', '/'):
            raise ValueError(f'{puzzle.id} step {step}: invalid operator')
        if any(type(k) is not int or not 0 <= k < puzzle.registers for k in (i, j, dst)):
            raise ValueError(f'{puzzle.id} step {step}: register index')
        a, b = registers[i], registers[j]  # read BOTH before writing
        if a is None or b is None:
            raise ValueError(f'{puzzle.id} step {step}: undefined source')
        if op == '+':
            value = a + b
        elif op == '-':
            value = a - b
        elif op == '*':
            value = a * b
        else:
            if b == 0 or a % b:
                raise ValueError(f'{puzzle.id} step {step}: inexact division')
            value = a // b
        if not 1 <= value <= puzzle.value_limit:
            raise ValueError(f'{puzzle.id} step {step}: value bound')
        registers[dst] = value
        if value in targets:
            covered.add(value)
    if covered != targets:
        raise ValueError(f'{puzzle.id}: missing {len(targets - covered)} targets')
    return len(program)


def parse_submission(stream):
    reader = csv.DictReader(stream)
    if reader.fieldnames != ['id', 'program']:
        raise ValueError('CSV columns must be exactly id,program')
    result = {}
    for row in reader:
        if row['id'] in result or None in row or row['program'] is None:
            raise ValueError('Duplicate ID or malformed CSV row')
        # Check the actual input bytes before normalizing JSON whitespace.
        if len(row['program'].encode('utf-8')) > MAX_BYTES:
            raise ValueError('Program cell exceeds byte limit')
        result[row['id']] = json.loads(row['program'])
    return result


def read_submission(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return parse_submission(stream)


def verify_submission(puzzles, programs, require_scored_ids=True):
    ids = {p.id for p in puzzles}
    if programs.keys() != ids:
        raise ValueError('Missing or extra submission IDs')
    if require_scored_ids and ids != {f'scored_{i:04d}' for i in range(1, 1001)}:
        raise ValueError('Expected all 1000 scored IDs')
    lengths = [validate_program(p, programs[p.id]) for p in puzzles]
    return {'puzzles': len(lengths), 'total_instructions': sum(lengths),
            'max_instructions': max(lengths, default=0),
            'max_program_bytes': max((len(encode(programs[p.id]).encode()) for p in puzzles), default=0),
            'all_valid': True}


