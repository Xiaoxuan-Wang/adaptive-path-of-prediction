# Changelog

## 0.1.0.dev1

- Long scores are analyzed in overlapping windows automatically. Analysis accepts dense windows beyond the training profile’s note count.
- The browser clears stale results when inputs change. CLI resume validates its inputs and settings, and batch analysis reports partial failures with a nonzero exit status.
- Training preflight lists work assignments. Directory input groups matching MusicXML work metadata, with an explicit manifest for work IDs.
- The private preview publishes a wheel, model archives, a prebuilt browser folder, sample scores and checksums.

## 0.1.0.dev0

The first release candidate packages Transformer Note APP for paired inference, MusicXML and MuseScore analysis, training on custom corpora and local browser operation. CSV v1 records deletion rank, retention score and the reconstruction cross-entropy for each deletion. The result map links the trajectory back to the notated notes.
