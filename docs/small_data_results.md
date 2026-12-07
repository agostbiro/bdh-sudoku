# Results of the study with 1,000 puzzles

The owner stopped the study on 2026-12-07. This file records the results up to the stop. The study
has no confirmation scores, no test scores and no claim.

## Status

- Run 1 (draw 1) is complete: 62,500 updates.
- Run 1 overfits. Thus the owner stopped the study after run 1 and asked for a fix against the
  overfitting. Run 2 stopped at update 9. Run 3 did not start.
- Five short pilots tested fixes against the overfitting. No pilot passed.
- The study used 34.85 of its 72 GPU hours.
- The runs folder `runs/small_data/` has the logs and the checkpoints. The folder is not in Git.

## The score of this file

The "progress score" is the number of solved puzzles of 10,000 fixed random puzzles of the
selection set at 512 passes. The trainer makes it with the EMA (exponential moving average) weights.
No puzzle of the selection set is on a solution grid of the training set.

## Run 1

Run 1 uses the settings of `search_2` on the 1,000 puzzles of draw 1. Each use of a puzzle gets a
new random symmetry.

| Update | Run 1 | `search_2` (all training puzzles) | Training loss of run 1 |
|---|---|---|---|
| 5,000 | 5,355 | 5,323 | 0.488 |
| 10,000 | 6,638 | 6,703 | 0.272 |
| 15,000 | 6,290 | 7,314 | |
| 20,000 | 5,391 | 7,881 | 0.067 |
| 30,000 | 3,962 | | 0.019 |
| 40,000 | 3,335 | | |
| 50,000 | 3,403 | | |
| 60,000 | 2,314 | 9,456 | 0.0034 |

Up to update 10,000, run 1 has the same scores as `search_2`. After that, the score of run 1 falls
and the score of `search_2` rises. The training loss of `search_2` does not go below about 0.27.
The training loss of run 1 goes to about 0.003.

## Pilots

Each pilot uses the seed and the draw of run 1 for 20,000 updates. The rate is constant after the
warmup. A progress score comes each 2,500 updates. The pass rule of a pilot was this: the score at
update 20,000 is more than 6,638, and it is not less than the score at update 15,000.

- `pilot_neurons_2048`: 2,048 neurons, not 8,192 (1,598,464 parameters).
- `pilot_dropout_1`: dropout 0.1 on the neuron activations `y` in training.
- `pilot_trm_optimizer`: the optimizer settings of TRM (Tiny Recursive Model). The rate is 1e-4,
  the weight decay is 1.0, beta_2 is 0.95 and the warmup is 2,000 updates. The batch stays 256.
- `pilot_dropout_3`: dropout 0.3.
- `pilot_flood_30`: flooding with level 0.3. If the loss of an update is less than 0.3, the update
  goes up the gradient. This pilot has 22,500 updates.

| Update | Neurons 2,048 | Dropout 0.1 | TRM optimizer | Dropout 0.3 | Flood 0.3 |
|---|---|---|---|---|---|
| 2,500 | 2,036 | 2,364 | 12 | 2,623 | 2,633 |
| 5,000 | 4,951 | 5,273 | 1,776 | 4,468 | 5,500 |
| 7,500 | 5,700 | 6,407 | 2,152 | 5,819 | 6,382 |
| 10,000 | 6,242 | 6,375 | 4,414 | 6,365 | 6,600 |
| 12,500 | 6,390 | 5,880 | 5,704 | 6,273 | 6,500 |
| 15,000 | 6,089 | 5,489 | 6,107 | 5,823 | 6,314 |
| 17,500 | 5,795 | 5,007 | 5,857 | 5,325 | 6,174 |
| 20,000 | 5,489 | 4,575 | 5,046 | 4,965 | 6,165 |
| 22,500 | | | | | 6,013 |
| Loss at 20,000 | 0.075 | 0.031 | 0.044 | 0.052 | 0.327 |

## Findings

- Each run with 1,000 puzzles has its highest score at about 6,100 to 6,640, between updates 7,500
  and 15,000. After that, the score falls.
- The fall starts when the training loss goes below about 0.3. Fewer neurons, dropout and the
  optimizer of TRM change only the speed of the loss. They do not stop the fall.
- Flooding keeps the training loss at about 0.33. The score still falls, but slower than in all
  other runs. Thus the model memorizes the training puzzles also at a constant loss.
- The best score is about 66% of the selection puzzles at 512 passes. The published result of
  TRM-MLP (TRM with a multilayer perceptron) on 1,000 puzzles is 87.4%. These two numbers use
  different puzzles and different numbers of steps. Thus they are not a comparison.
- Early stopping on the selection set gives about 6,400 to 6,640 on draw 1. The study did not
  test it on other draws or seeds.
- All results come from one seed and one draw.
- The GPU runs are not the same bit for bit. The flood pilot and run 1 have the same settings
  before the flood starts. Their losses agree to about 5 digits at updates 50 to 100, and then
  they become a little different.

## Code of the pilots

The commits after the training code of the study add the settings `dropout`, `neurons` and `flood`
and the pilot configs in `configs/small_data/pilots/`. These commits change `model.py` and
`checkpoint.py`, which are part of the score code. Thus
`tests/test_report.py::test_public_results_of_the_repo_agree_with_the_code` fails on this branch:
the frozen results of the main project have the checksum of the old score code. The default
values of the new settings give the same model as before.
