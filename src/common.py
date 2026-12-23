"""Paths of the release. (The internal version also reads the data folder and the hashing salt; neither is released.)"""
import pathlib
HERE = pathlib.Path(__file__).resolve().parent.parent; RES = HERE/'results'; CACHE = HERE/'cache'; CACHE.mkdir(exist_ok=True)
