"""Synthetic, benign science items for demos and tests: short-answer cell-biology facts, multiple-choice versions,
explanation sentences, and generated numeric problems (unit conversion, Michaelis-Menten kinetics, dilution).

Everything is generated from the small tables below with a seeded RNG; nothing comes from a real benchmark.
"""
from __future__ import annotations

import numpy as np

# (question, answer, aliases separated by |, plausible wrong answer, one-sentence explanation)
FACTS = [
    ("Which organelle is the main site of ATP synthesis in eukaryotic cells?", "mitochondrion", "mitochondria",
     "Golgi apparatus",
     "ATP is made mainly in the mitochondrion by oxidative phosphorylation across the inner membrane"),
    ("What molecule carries amino acids to the ribosome?", "transfer RNA", "tRNA", "messenger RNA",
     "transfer RNA molecules carry amino acids to the ribosome and pair with codons on the messenger RNA"),
    ("Which enzyme unwinds the DNA double helix during replication?", "helicase", "DNA helicase", "ligase",
     "helicase separates the two DNA strands at the replication fork using energy from ATP"),
    ("What is the main structural protein of the extracellular matrix in skin?", "collagen", "", "keratin",
     "collagen fibres give the dermal extracellular matrix its tensile strength"),
    ("Which ion's influx triggers neurotransmitter release at a chemical synapse?", "calcium", "Ca2+|calcium ions",
     "chloride", "calcium entering the presynaptic terminal triggers vesicle fusion and transmitter release"),
    ("What process do plants use to convert light energy into chemical energy?", "photosynthesis", "", "glycolysis",
     "photosynthesis uses light energy to fix carbon dioxide into sugars in the chloroplast"),
    ("Which organelle contains hydrolytic enzymes that degrade macromolecules?", "lysosome", "lysosomes",
     "peroxisome", "the lysosome is an acidic compartment whose hydrolases break down proteins lipids and sugars"),
    ("What is the monomer of a protein?", "amino acid", "amino acids", "nucleotide",
     "proteins are chains of amino acids joined by peptide bonds"),
    ("Which base pairs with adenine in DNA?", "thymine", "T", "cytosine",
     "adenine pairs with thymine through two hydrogen bonds in double stranded DNA"),
    ("Which base replaces thymine in RNA?", "uracil", "U", "guanine",
     "RNA uses uracil in place of thymine so adenine pairs with uracil"),
    ("What is the brief reversal of membrane potential that propagates along an axon called?", "action potential",
     "spike", "resting potential", "an action potential is a regenerative depolarisation carried by sodium channels"),
    ("In which phase of mitosis do chromosomes align at the cell equator?", "metaphase", "", "anaphase",
     "during metaphase the spindle aligns the chromosomes on the metaphase plate"),
    ("What is the covalent bond linking two amino acids called?", "peptide bond", "amide bond", "glycosidic bond",
     "a peptide bond forms between the carboxyl group of one amino acid and the amino group of the next"),
    ("Which cytoskeletal filament is built from tubulin?", "microtubule", "microtubules", "actin filament",
     "microtubules are hollow polymers of alpha and beta tubulin dimers"),
    ("Which pump maintains sodium and potassium gradients across the plasma membrane?", "sodium-potassium pump",
     "Na+/K+-ATPase|Na/K ATPase", "proton pump", "the sodium potassium pump exports three sodium ions and imports two "
     "potassium ions per ATP"),
    ("Which molecule is the main energy currency of the cell?", "ATP", "adenosine triphosphate", "NADH",
     "ATP stores energy in its phosphoanhydride bonds and powers most cellular work"),
    ("Where in a eukaryotic cell does transcription take place?", "nucleus", "the nucleus", "cytoplasm",
     "transcription of nuclear genes happens in the nucleus before mRNA export"),
    ("What type of microscopy detects light emitted by excited fluorophores?", "fluorescence microscopy",
     "fluorescence", "electron microscopy", "fluorescence microscopy excites fluorophores and images their emission"),
    ("What is the SI unit of electrical resistance?", "ohm", "Ω|ohms", "volt",
     "the ohm is the SI unit of resistance equal to one volt per ampere"),
    ("Which gas is released as a by-product of photosynthesis?", "oxygen", "O2", "carbon dioxide",
     "oxygen is released when water is split in the light reactions of photosynthesis"),
    ("Which organelle modifies and sorts proteins for secretion?", "Golgi apparatus", "Golgi|Golgi complex",
     "ribosome", "the Golgi apparatus glycosylates sorts and packages proteins for secretion"),
    ("What is a heritable change in a DNA sequence called?", "mutation", "", "translation",
     "a mutation is a change in the DNA sequence that can be passed to daughter cells"),
    ("Which law relates absorbance to concentration and path length?", "Beer-Lambert law", "Beer's law",
     "Hooke's law", "the Beer Lambert law states absorbance equals molar absorptivity times path length times "
     "concentration"),
    ("Which molecule stores genetic information in most organisms?", "DNA", "deoxyribonucleic acid", "RNA",
     "DNA stores genetic information as a sequence of four bases"),
]

UNIT_CHOICES = {
    "concentration": ["M", "mM", "µM", "nM"],
    "molar mass": ["Da", "kDa"],
    "length": ["m", "µm", "nm", "mm"],
    "time": ["s", "ms", "min"],
    "volume": ["L", "mL", "µL"],
}


def numeric_items(n=60, seed=0):
    """Generated numeric problems. Returns list of dicts: item_id, question, value (answer), unit, dim, kind."""
    from .core_units import canon_unit
    rng = np.random.default_rng(seed)
    out = []
    kinds = ["convert", "kinetics", "dilution"]
    for i in range(n):
        kind = kinds[i % 3]
        if kind == "convert":
            dim = rng.choice(list(UNIT_CHOICES))
            u1, u2 = rng.choice(UNIT_CHOICES[dim], 2, replace=False)
            v = float(np.round(rng.uniform(1, 99), 1))
            ans = v * canon_unit(u1)[1] / canon_unit(u2)[1]
            q = f"Convert {v:g} {u1} to {u2}."
            out.append(dict(question=q, value=ans, unit=str(u2), dim=str(dim), kind=kind))
        elif kind == "kinetics":
            vmax = float(rng.integers(2, 40))
            km = float(rng.integers(1, 30))
            s = float(rng.integers(1, 60))
            ans = vmax * s / (km + s)
            q = (f"An enzyme has Vmax = {vmax:g} µM/s and Km = {km:g} µM. What is the initial rate at a substrate "
                 f"concentration of {s:g} µM?")
            out.append(dict(question=q, value=ans, unit="µM/s", dim="concentration/time", kind=kind))
        else:
            c1 = float(rng.integers(1, 20) * 50)
            v1 = float(rng.integers(1, 20))
            v2 = float(rng.integers(2, 10) * 100)
            ans = c1 * v1 / v2
            q = f"You dilute {v1:g} µL of a {c1:g} mM stock to a final volume of {v2:g} µL. What is the final " \
                f"concentration?"
            out.append(dict(question=q, value=ans, unit="mM", dim="concentration", kind=kind))
    for i, d in enumerate(out):
        d["item_id"] = f"num{i:03d}"
    return out


def fmt_value(v: float, sig=3) -> str:
    return f"{v:.{sig}g}"


def mc_items(seed=0):
    """Four-option versions of FACTS: dict(item_id, question, options {A..D}, key)."""
    rng = np.random.default_rng(seed)
    answers = [f[1] for f in FACTS]
    out = []
    for i, (q, a, _al, wrong, _e) in enumerate(FACTS):
        others = [x for x in answers if x not in (a, wrong)]
        opts = [a, wrong] + list(rng.choice(others, 2, replace=False))
        rng.shuffle(opts)
        letters = "ABCD"
        out.append(dict(item_id=f"mc{i:03d}", question=q, options=dict(zip(letters, opts)),
                        key=letters[opts.index(a)]))
    return out


FILLER_WORDS = ("cell membrane protein signal pathway receptor channel buffer sample assay measurement kinase "
                "vesicle nucleus culture microscope image filter wavelength gradient flux enzyme substrate "
                "product inhibitor ligand binding domain sequence gene expression model data analysis method "
                "result increase decrease rapid slow stable transient local global response control").split()

STEMS = ["what is the effect of", "which of the following best describes", "in a typical experiment how does",
         "explain why the", "what happens to the"]


def random_questions(n=80, seed=0, words=(12, 20)):
    """Unique science-flavoured question strings: a generic stem plus random filler words. They share only their
    stems, so long word n-grams identify an item uniquely while short ones collide by chance."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        k = int(rng.integers(*words))
        out.append(f"{STEMS[rng.integers(len(STEMS))]} " + " ".join(rng.choice(FILLER_WORDS, k)) + "?")
    return out
