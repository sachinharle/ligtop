#!/usr/bin/env python
"""Kept for the old invocation: this is now `ligtop pdb2sdf`, which ships with the package.

    ligtop pdb2sdf complex.pdb -o lig.sdf [--smiles [RES:]SMILES] [--compare-obabel] [--list]

Everything is forwarded there, so the two behave identically. The earlier --chain, --resnum and --name
options are gone: use --resname to choose between several HETATM groups.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
try:
    from ligtop.cli import main
except ImportError:  # pragma: no cover
    sys.exit("cannot import ligtop; run this from a checkout or `pip install ligtop`")

if __name__ == "__main__":
    main(["pdb2sdf"] + sys.argv[1:])
