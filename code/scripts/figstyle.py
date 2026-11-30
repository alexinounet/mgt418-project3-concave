"""Print style for the report figures: every figure is drawn at its final printed size (inches) and
included at natural scale (no rescaling in LaTeX), so all fonts appear at 7-8 pt in the PDF."""
import os
import matplotlib as mpl

TEXTWIDTH_IN = 6.89          # A4 with 1.75 cm margins


def apply_print():
    mpl.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "lines.linewidth": 1.2, "lines.markersize": 3, "axes.titlepad": 3,
        "axes.labelpad": 2, "savefig.pad_inches": 0.02,
    })


def default_out(root):
    """Report figure folder if the report sits next to the code, otherwise code/figures."""
    rep = os.path.join(root, "..", "report", "figures")
    out = rep if os.path.isdir(os.path.dirname(rep)) else os.path.join(root, "figures")
    os.makedirs(out, exist_ok=True)
    return out
