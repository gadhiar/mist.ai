"""The daily scorecard: lines B1-B17 recomputed on read from stored facts.

`facts` holds the frozen inputs, `rules` and `leak` the pure, versioned rules over them. A fixed
rule fixes history, because nothing derived is stored.
"""
