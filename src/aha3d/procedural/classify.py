"""Tokenize object and material names for appearance fitting."""
import re


def tokens(name):
    return [t for t in re.split(r'[^a-z]+', name.lower()) if t]
