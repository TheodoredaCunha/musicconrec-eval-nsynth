# NSynth data

Extract the JSON/WAV versions of the official NSynth train, validation and test
splits here. The expected layout is:

- nsynth-train/examples.json
- nsynth-train/audio/*.wav
- nsynth-valid/examples.json
- nsynth-valid/audio/*.wav
- nsynth-test/examples.json
- nsynth-test/audio/*.wav

The loader also accepts the extra archive wrapper, e.g.
nsynth-train.jsonwav/nsynth-train/. The dataset itself is not included.
