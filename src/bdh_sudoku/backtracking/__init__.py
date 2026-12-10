"""A BDH model with hand-written weights that solves a Sudoku with a backtracking search.

- `graph`: a builder for the three graphs of a model (gx, gy, gs) and for the weights that read
  the tokens of a puzzle.
- `circuit`: the neurons and the edges of the search, and the weights that read the puzzle.
- `kernel`: one round of the model, with matrices and on lists of edges.
- `fast` and `kernel.c`: the same round in C, and the function that solves puzzles with it.
- `search`: the same search as a normal program. The tests compare the model with it.
- `evaluate`: the run on the puzzles of `train.csv`.
- `report`: the tables and the figures of the backtracking notebook.
"""
