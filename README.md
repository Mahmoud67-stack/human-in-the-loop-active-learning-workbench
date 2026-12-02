# Human-in-the-Loop Active Learning Workbench

Compare random, entropy-based, and diversity-based sample selection with the same classifier,
starting labels, synthetic pool, test set, and total label budget. The simulator reveals only
the label of the selected example. TF-IDF fits the unlabeled pool and never reads the test split.

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
python active.py --budget 35 --output demo
python label.py --budget 10 --output my-labels.csv
```

The simulator exports learning curves as JSON and the annotation order as CSV. Diversity picks
the example least similar to its closest labeled example. The keyboard-only labeling session
uses uncertainty to select each next example, shows text labels and numeric choices, and saves
your labels with a provenance column. The manual budget counts presented examples, including
skips, and you can quit early. Its initial examples use known synthetic labels.

All data is generated from a seed. The evaluation measures learning behavior on this synthetic
classification task. It does not establish how any strategy will perform on real support data.
