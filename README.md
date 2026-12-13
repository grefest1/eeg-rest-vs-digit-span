# Can EEG distinguish a digit-span task recording from eyes-closed rest?

An exploratory, participant-held-out baseline on **OpenNeuro ds003838**. The model predicts the **recording condition**, not whether a person is currently remembering something. This is an AI-assisted portfolio starter; validate and explain the design before presenting it as your own independent work.

## Open the notebook

- Open [the notebook](EEG_Rest_vs_Digit_Span.ipynb) to read the method, run the pipeline and plot the results.
- Use Python 3.10–3.12. From this folder:

  ```sh
  python -m venv .venv
  source .venv/bin/activate    # macOS / Linux
  python -m pip install -r requirements.txt
  jupyter lab
  ```

- Quick test (no dataset access): `python eeg_pipeline.py`. This uses **simulated signals**; its score has no neuroscientific meaning.
- Public-data pilot: `python eeg_pipeline.py --real --participants 8 --output pilot_results.json`. It uses HTTP Range reads rather than cloning the entire dataset. It takes time, needs network access, and may transfer substantially more than the requested EEG excerpt because of HDF5 chunking. The run records the requested IDs, exclusions and successfully fetched EEG volume. Start with 4 to troubleshoot connectivity; use more participants for a more useful evaluation.
- Confirm that the working directory is this project folder before running the notebook. Raw recordings are not bundled or tracked.

## Design

1. Pair the eyes-closed rest and digit-span session recordings for each subject. Read an equal number of non-overlapping, 4-second scalp-EEG windows starting 10 seconds into each recording. The task-recording label **does not** guarantee a memory trial: this session can contain listening, practice, responses and breaks.
2. Select five midline/occipital electrodes (Fz, Cz, Pz, O1, O2). Estimate log relative theta, alpha and beta power via Welch’s method. The EEG file layout, channels and snapshot tag are checked before processing. Basic finite/flat checks are not a substitute for independent artifact annotation.
3. Compare a prior-only classifier with standardized logistic regression. Use four folds (or fewer if needed) grouped by participant; the scaler and model are fitted inside each training fold. Average the held-out window probabilities **per recording** before scoring. Report balanced accuracy, fold scores and a confusion matrix.
4. Compare **alpha only** and **without alpha** as a check on what the classifier may be picking up. Because these are relative features normalized by total power, removing the explicit alpha features does **not** remove all indirect alpha information.

## Interpret carefully

- Eyes were closed at rest. The task session differs in eye state, auditory input, timing, possible movements/speech, and recording order. Strong separation is **not evidence that the model isolated working memory**. Removing alpha alone cannot rule out those alternatives.
- The small fixed subset is a reproducibility pilot, not a population estimate; binary accuracy on these recordings is not a clinical or real-world cognitive measurement.
- A cleaner next step is to compare **memorize vs. passive-listen trials** within the same task recording, aligned to the same event phase and matched by digit-list length, retaining participant-grouped evaluation.

## Data and citation

- OpenNeuro [ds003838 v1.0.6](https://openneuro.org/datasets/ds003838/versions/1.0.6), CC0 as stated in the dataset description. For the originally linked [v1.0.3](https://openneuro.org/datasets/ds003838/versions/1.0.3), see the archive; this implementation uses the public bucket and checks that its metadata matches v1.0.6.
- Pavlov, Y. G., Kasanov, D., Kosachenko, A. I., Kotyusov, A. I., & Busch, N. A. (2022). *Pupillometry and electroencephalography in the digit span task*. Scientific Data 9, 325. [DOI](https://doi.org/10.1038/s41597-022-01414-2).
