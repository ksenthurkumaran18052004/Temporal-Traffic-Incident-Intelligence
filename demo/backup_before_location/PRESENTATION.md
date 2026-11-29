# Demo run guide

## Before the talk
1. Plug in the laptop and close heavy apps.
2. Double-click `demo\run_demo.bat`. The browser opens at http://127.0.0.1:8765 after about 30 seconds.
3. Leave the black window open. It is the demo server. No internet is needed.
4. Full screen the browser (F11).

Backup if anything fails: show `figures\detections_real_clips.png`.

## Walkthrough (about 4 minutes)
1. **Problem (30 s).** Reviewing traffic-camera footage by hand is slow. Goal: from one clip, say what kind of crash happened and when.
2. **A success: Clip 6 (1 min).** Play it. Ask the audience to guess the crash type. Show the five bars, then the score curve; click the peak to jump the video there. Press *Reveal the true answer*: t-bone is right, and the time is off by 0.8 s.
3. **A miss: Clip 8 (45 s).** A rear-end crash that the model calls single-vehicle with high confidence. Say so plainly: rear-end, sideswipe and head-on are where it fails.
4. **Live run (45 s).** Press *Run model live on this clip*. It takes about 20 to 35 seconds, so explain the pipeline on the *How it works* tab while it runs. The architecture picture there shows the best research model; the demo uses the smaller DINOv2-base.
5. **Results (1 min).** On the *Results* tab: 0.518 on 1,520 real test clips against 0.329 for always guessing the commonest class. Then the lessons learned.

## Numbers to know
| | Demo model | Naive guess |
|---|---|---|
| Crash type accuracy | 0.518 | 0.329 |
| Time score, 1 s tolerance | 0.267 | 0.148 |
| Location score | 0.269 | 0.252 |
| Macro F1 | 0.270 | |

The 15 demo clips were drawn at random, 3 per crash type. The model gets 6 right: all single and t-bone clips and none of the other three types.

## Likely questions
- **Why is it only 50%?** There are five classes and only about 400 real training clips per fold. The benchmark paper's best trained baseline is 0.471 (its training setup differs, so compare loosely). People reach 0.92.
- **Why do rear-end, sideswipe and head-on fail?** There are few real examples. These types also depend on how vehicles move relative to each other, which is a likely but untested explanation. Synthetic data raised accuracy but made the model ignore these classes.
- **Did temporal modeling help?** Only a little. With ResNet-18, the proposal's backbone, a GRU did not beat averaging the frames. The number of frames, 4 to 64, made no difference.
- **Does it find where the crash happens?** No. That score is barely above guessing the image centre.
- **Can it detect whether a crash happened at all?** No. Every training clip contains a crash, so on an ordinary video it will still name a crash type.

Footage: ACCIDENT benchmark, CC BY-NC-SA 4.0 (non-commercial, with attribution).
