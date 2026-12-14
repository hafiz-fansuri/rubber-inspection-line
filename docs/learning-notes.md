# Learning notes

The software ideas used in this project, explained with comparisons from electronics and control.

## Machine learning

- **Classifier vs detector.** A detector draws boxes around every defect in a photo; a classifier
  answers one question about one picture ("defect or good?"). Like a proximity *switch* (yes/no)
  versus a laser *scanner* (where exactly). This project uses a classifier on small tiles.
- **Transfer learning.** ResNet18 was already trained on 1.2 million everyday photos, so it already
  "sees" edges and textures. We only re-tune it on rubber. Like re-calibrating a sensor that already
  works, instead of building a new one.
- **Train / validation / test split.** Training data teaches; validation picks the best epoch;
  the test set is never touched until the end. Like calibrating with one set of reference weights and
  checking with a *different* set. The split is decided by the photo's name, so tiles from one photo
  never end up on both sides.
- **Epoch.** One full pass over the training data.
- **Probability and threshold.** The model outputs "fault probability" 0–100 %. The *threshold* turns
  it into a decision, exactly like a comparator turning an analogue voltage into a digital output.
  Lower threshold = more sensitive = more false alarms.
- **Recall and false rejects.** Recall = share of real defects caught. False reject = good part thrown
  away. You can't improve both by moving the threshold; it's a trade-off, like the gain on a noisy sensor.
- **Fair A/B test.** Two models are compared on the *same* test tiles. Comparing each model on its own
  test set would be like testing two multimeters on different batteries.
- **Why a whole photo needs a stricter threshold.** If each tile has a small chance of a false
  alarm, 32 tiles together almost always have at least one, the same way a system with 32 parts in
  series fails more often than one part.

## Training speed

- **DataLoader workers.** Several CPU processes decode and resize images while the GPU computes. Like
  a buffer/FIFO that keeps an actuator fed instead of waiting on each sample.
- **Mixed precision (AMP).** Most maths runs in 16-bit floating point instead of 32-bit, which the
  GPU does about twice as fast; a *gradient scaler* stops tiny numbers rounding to zero. Like using a
  12-bit ADC where 16-bit precision isn't needed.

- **RAM vs disk.** RAM is working memory (like a PLC's scan memory); disk is storage (like an SD card
  for logs). The first 6,000-photo training ran out of *RAM*: on Windows every worker process loads
  its own copy of PyTorch (~1.5 GB), and 4 workers × 3 loaders added up to ~18 GB on a 16 GB laptop.
  More disk space could not fix that; fewer workers did.
- **Many small files on a spinning drive.** The external E: drive managed ~67 file reads per second,
  because each small file means a head seek, like a slow fieldbus polling many nodes one by one.
  Copying the 144 MB of tiles to the internal SSD (C:) made each epoch 3–6× faster.

## Web app

- **Client and server.** `app.py` (server) runs the model and answers requests; the browser (client)
  draws the line and makes decisions. Like a PLC (server) and an HMI panel (client).
- **API / JSON.** The fixed list of requests the server understands (`/api/next`, `/api/inspect`...)
  and the text format of the answers. Like a Modbus register map.
- **Polling / retry.** If the server doesn't answer, the page waits 2 s and tries again, like a
  watchdog that re-initialises a lost fieldbus link.
- **Escaping.** Text from the server is converted so the browser shows it as text and never runs it
  as code. Like an opto-isolator between an outside signal and your logic.
- **`aria-live`.** A hidden area that screen readers read aloud when it changes, so a blind user hears
  each decision.
- **Responsive layout.** The same page rearranges itself for narrow screens using CSS rules that
  depend on the screen width.

## Testing

- **Self-check scripts (`test_*.py`).** Small programs that call the code with known inputs and check
  the outputs with `assert`. If anything is wrong the script stops with an error. Like a
  power-on self-test.
- **Test-first.** `tile_positions()` was written by first writing the test, watching it fail, then
  writing the function until the test passed. You know the test can actually catch a mistake.
