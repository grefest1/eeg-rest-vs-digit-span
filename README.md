# Can brain-wave recordings tell rest from a memory task?

**A visual machine learning experiment using electroencephalography (EEG).**

Imagine you have two short recordings from the same person. One was taken while they rested with their eyes closed. The other came from a session where they listened to strings of digits and sometimes repeated them back. Could a simple model tell the recordings apart? And if it could, **what would it have learned?**

![Illustration: two simulated signal traces, one for eyes-closed rest and one for the digit-span session. Differences may reflect more than memory.](docs/overview.svg)

**[Play Signal Lab in your browser](https://signal-lab-eeg.closedalbatross6.chatgpt.site)** · No downloads or sign-in.

## Why this matters

The project asks how to tell whether a model learned a meaningful signal or an easier clue. Imagine a headset that claims to spot concentration. If it mainly reacts to closed eyes, it might mistake a quiet pause for focus. A related problem was demonstrated in [a 2024 study of brain-wave classifiers](https://doi.org/10.3389/fnins.2024.1373515): an evaluation can look much stronger when it tests on clips from the same people it trained on. Testing on new people helps address that problem; it still does not rule out clues such as eye state.

The practical lesson is to test on the people and conditions where a model would actually be used, and to check alternative explanations before making claims about attention or memory. This project illustrates those checks. It does not measure focus, diagnose disease, or validate a headset.

## Try the experiment

The browser version has four missions: read a two-second trace, remove a simulated rhythm, compare two train/test splits, and decide what evidence a hypothetical fatigue alert would need on the Astana–Karaganda road. Each answer opens a separate explanation screen. The scenarios are fictional; [the road-safety guidance](https://www.gov.kz/org/transport/press/news/details/1268801?lang=ru) and [the research on data leakage](https://doi.org/10.3389/fnins.2024.1373515) are real.

[Get the interactive demo](docs/index.html): use GitHub’s **Download raw file** button, then open the saved HTML file in a browser. No Python or sign-in needed. Compare simulated waves, guess which recording is which, and try to spot the hidden clue. **The demo uses invented signals; it does not run the research model or show its accuracy.**

### A 30-second challenge, right here on GitHub

Suppose the model sorts the recordings correctly, even for people it has never seen. What would you test before saying it recognized a memory task?

<details>
<summary>Reveal the catch</summary>

**What if it learned whether the person's eyes were closed?** The rest session explicitly required closed eyes. The other session also includes listening, speaking, and pauses. Success on new participants helps rule out remembering particular people, but it does not tell us which difference the model used.

A more controlled follow-up would compare **memorize vs. listen-only** trials from the same task session, with the same number of digits and the same part of each trial. That narrows the question without pretending every remaining difference has disappeared.

</details>

## What the model actually sees

| Step | What happens | Why it matters |
| --- | --- | --- |
| **Record** | A cap with electrodes measures small changes in electrical voltage at the scalp. This is electroencephalography (EEG). | The signal reflects a mixture of activity and noise; it does not contain readable thoughts. |
| **Summarize** | Take equal sets of four-second clips from the two recordings. Estimate the share of signal power in three frequency ranges (theta, alpha and beta) at five electrodes. | A simple model can compare a few numbers rather than thousands of raw voltage readings. |
| **Train and test** | Fit a logistic regression classifier. Keep all recordings from each participant together, and test on people absent from the training fold. | Mixing clips from the same person into both sets could make the model look better than it really is. |
| **Score** | Combine predictions for clips from the same recording. Report balanced accuracy, the average of the two conditions’ correct classification rates. | One long recording does not get extra votes in the reported score. |

## Where this experiment can fool us

- **Two conditions differ in more than memory.** Eye state, listening, speech, movement, timing and recording order are plausible alternative explanations. The digit-span session contains practice and breaks too, so its label does not mean every clip contains a memory trial.
- **The alpha comparison is a clue, not a verdict.** The notebook compares an alpha-only model with one that omits explicit alpha features. Since power in each band is expressed as a share of total power, alpha can still affect the remaining features indirectly.
- **Limited checks for noise.** The code rejects flat or invalid windows, but it does not independently annotate eye blinks, muscle activity or other artifacts.
- **What’s verified so far.** The notebook and tests ran on simulated signals. No real-data accuracy is reported in this repository. This is an exploratory, AI-assisted project, not a tool for measuring a person’s memory or health.

## Reproduce it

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

## Data and references

- OpenNeuro [ds003838 v1.0.6](https://openneuro.org/datasets/ds003838/versions/1.0.6), CC0 as stated in the dataset description. For the originally linked [v1.0.3](https://openneuro.org/datasets/ds003838/versions/1.0.3), see the archive; this implementation uses the public bucket and checks that its metadata matches v1.0.6.
- Pavlov, Y. G., Kasanov, D., Kosachenko, A. I., Kotyusov, A. I., & Busch, N. A. (2022). *Pupillometry and electroencephalography in the digit span task*. Scientific Data 9, 325. [DOI](https://doi.org/10.1038/s41597-022-01414-2).
