"""
Optional helper (not used by the main pipeline): look up a SMILES string on PubChem
by ingredient name. Needs internet access and `pip install pubchempy`.

    python tools/pubchem_lookup.py "Cocamidopropyl betaine" "Decyl glucoside"

The main models use the BASF supplier chemistry in data/BASF_Surfactants_Information.csv
instead of PubChem structures, so you only need this if you extend the ingredient list.
"""

import sys
import time

import pubchempy as pcp


def lookup_smiles(name: str) -> dict:
    try:
        hits = pcp.get_compounds(name, "name")
    except Exception as e:                       # network / API problems
        return {"name": name, "cid": None, "smiles": None, "error": str(e)}
    if not hits:
        return {"name": name, "cid": None, "smiles": None, "error": "no match"}
    c = hits[0]
    return {"name": name, "cid": c.cid, "smiles": c.canonical_smiles, "error": None}


if __name__ == "__main__":
    for n in sys.argv[1:] or ["Cocamidopropyl betaine", "Decyl glucoside"]:
        print(lookup_smiles(n))
        time.sleep(0.3)                          # be polite to the free API
