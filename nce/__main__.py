"""Works out beforehand what the engine has to know about a character, see prepared.py:

python -m nce prepare alex.glb"""

import argparse

from .prepared import prepare

if __name__ == "__main__":
    a = argparse.ArgumentParser(prog="python -m nce", description="Writes beside a character what the engine has to know about it.")
    a.add_argument("what", choices=["prepare"])
    a.add_argument("character", nargs="+", help="a .glb file")
    for file in a.parse_args().character:
        print(prepare(file))
