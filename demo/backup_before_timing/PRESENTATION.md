# Demo run guide

## Before the talk
1. Plug in the laptop and close heavy apps.
2. Double-click `demo\run_demo.bat`. The browser opens at http://127.0.0.1:8765 after about 30 seconds.
3. Leave the black window open. It is the demo server. No internet is needed.
4. Full screen the browser (F11).

Backup if anything fails: show `figures\detections_real_clips.png`.

## Walkthrough (about 5 minutes)
1. **Problem (30 s).** Reviewing traffic-camera footage by hand is slow. Goal: from one clip, say what kind of crash happened and when.
2. **A success: Clip 6 (1 min).** Play it. Ask the audience to guess the crash type. Show the five bars, then the score curve; click the peak to jump the video there. Press *Reveal the true answer*: t-bone is right, and the time is off by 0.8 s.
3. **A miss: Clip 8 (45 s).** A rear-end crash that the model calls single-vehicle with high confidence. Say so plainly: rear-end, sideswipe and head-on are where it fails.
4. **Live run (45 s).** Press *Run model live on this clip*. It takes about 20 to 50 seconds, so explain the pipeline on the *How it works* tab while it runs. The architecture picture there shows the best research model; the demo uses the smaller DINOv2-base.
5. **Where it happened (45 s).** On Clip 5, press *Go to the model's guess* to show the glow and orange circle, then *Reveal the true answer* to show the green box. The location model ran on Quest ahead of time; say so. It does not run during *Run model live*.
6. **Results (1 min).** On the *Results* tab: 0.518 on 1,520 real test clips against 0.329 for always guessing the commonest class. Then the lessons learned.

## Numbers to know
| | Demo model | Naive guess |
|---|---|---|
| Crash type accuracy | 0.518 | 0.329 |
| Time score, 1 s tolerance | 0.267 | 0.148 |
| Location score (heat-map model) | 0.485 | 0.252 |
| Location if given the true time | 0.777 | 0.252 |
| Location, first version | 0.269 | 0.252 |
| Macro F1 | 0.270 | |

The 15 demo clips were drawn at random, 3 per crash type. The model gets 6 right: all single and t-bone clips and none of the other three types.

## Likely questions
- **Why is it only 50%?** There are five classes and only about 400 real training clips per fold. The benchmark paper's best trained baseline is 0.471 (its training setup differs, so compare loosely). People reach 0.92.
- **Why do rear-end, sideswipe and head-on fail?** There are few real examples. These types also depend on how vehicles move relative to each other, which is a likely but untested explanation. Synthetic data raised accuracy but made the model ignore these classes.
- **Did temporal modeling help?** Only a little. With ResNet-18, the proposal's backbone, a GRU did not beat averaging the frames. The number of frames, 4 to 64, made no difference.
- **Does it find where the crash happens?** Often it gets close, not always exactly. The score is 0.485, against 0.252 for guessing the image centre and 0.269 for our first version. On the 15 demo clips the guess falls inside the labelled box 3 times. The boxes are often very small.
- **What limits it?** Timing. When the model is looking at the wrong moment, the location is usually wrong too. With the true time it scores 0.777.
- **How does that compare with the paper?** The paper's best, Molmo, scores 0.488 end to end. That is not a like-for-like comparison: Molmo was not trained on this data, while our model trained on 507 labelled real clips plus synthetic clips.
- **Can it detect whether a crash happened at all?** No. Every training clip contains a crash, so on an ordinary video it will still name a crash type.

Footage: ACCIDENT benchmark, CC BY-NC-SA 4.0 (non-commercial, with attribution).
