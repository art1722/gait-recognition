"""GaitGraph2 OUMVLP transfer to CASIA-B HRNet (code version 4).

Ported from the V3 Colab notebook ``GaitGraph2_Matched60_AdaBN_Colab.ipynb``.
The numerical logic is copied unchanged; only notebook globals became explicit
arguments, and Colab-only steps (Drive mount, inline display) moved to the thin
Colab runner in ``notebooks/gg2_colab.ipynb``.

The GaitGraph-1 code in the parent ``gaitrec`` package is untouched.
"""
