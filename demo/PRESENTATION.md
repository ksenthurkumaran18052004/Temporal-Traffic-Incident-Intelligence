# Demo run guide

## Before the talk
1. Plug in the laptop and close heavy apps.
2. Double-click `demo\run_demo.bat`. The browser opens at http://127.0.0.1:8765 after about 30 seconds.
3. Leave the black window open. It is the demo server. No internet is needed.
4. Full screen the browser (F11).

Backup if anything fails: show `figures\detections_real_clips.png`.

## Say this early
The saved predictions come from the **new model, run on Quest**. *Run the first model live* and video uploads use the **first, smaller pipeline**, so a live result can differ from the saved one.

## Walkthrough (about 5 minutes)
1. **Problem (30 s).** Reviewing traffic-camera footage by hand is slow. Goal: from one clip, say what kind of crash happened, when and where.
2. **A success: Clip 13 (1 min).** Play it. Show the five bars and the score curve. Press *Reveal the true answer*: head-on is right (the model was only 44% sure) and the time is within half a second. The first model called it t-bone and missed by 11 s. Say that you picked this clip to show a success.
3. **Where it happened (30 s).** On Clip 10, press *Go to the model's guess* to show the glow and orange circle, and point at that spot. Then press *Reveal the true answer*: the video jumps 1.7 s later, and the green labelled box appears around that spot. The two marks are not on screen together. The crash type is wrong on this clip, so say so.
4. **A miss: Clip 8 (30 s).** A rear-end crash that the model calls single-vehicle with 77% confidence, and the time is off too.
5. **Live run: Clip 6 (45 s).** The saved answer is t-bone (right, but 4 s off). Press *Run the first model live*. It takes about 20 to 50 seconds; explain the pipeline on the *How it works* tab meanwhile. Choose the clip again to get the saved prediction back. The architecture picture on that tab shows the earlier study's best classifier, not either demo model.
6. **Results (1 min and a half).** On the *Results* tab: timing within 1 s went from 23% to 45%; location from 0.485 to 0.603. Then the blind-guess check: 33% from clip length alone.

## Numbers to know (1,520 real test clips)
| | New | First model | Simple guess |
|---|---|---|---|
| Crash type accuracy | 0.505 | 0.518 | 0.329 (commonest type) |
| Macro F1 | 0.367 | 0.270 | |
| Timed within 1 s | 45.1% | 23.1% | 32.9% (clip length only) |
| Time score, 1 s tolerance | 0.469 | 0.267 | 0.386 (clip length only) |
| Location score | 0.603 | 0.485* | 0.252 (image centre) |
| Location if given the true time | 0.777 | 0.777 | |

\* The heat-map model at the first model's crash time. The very first location output, before the heat-map model, scored 0.269.

**The 15 demo clips** were drawn at random, 3 per crash type. The new model gets 7 types right (first model: 6) but times only **1** within 1 s (first model: 2; blind guess: 5). That is far below its 45% on the whole test set, so do not judge timing from these 15, and do not claim it is better on them. Its location guess is inside the labelled box on 2 of 15.

## Likely questions
- **Is the timing just learned habit?** Partly. Crashes in this dataset tend to come early (half of test clips by 4.8 s). A guess from clip length alone times 33% within 1 s; our model times 45%. The extra comes from the video. On other footage the habit part would not help.
- **Where does the video help most?** Within 1 s, against the blind guess: t-bone 64% vs 35%, head-on 53% vs 31%, sideswipe 42% vs 32%. On single-vehicle (32% vs 34%) and rear-end (31% vs 27%) it is close to the blind guess.
- **Didn't your first model beat the midpoint?** Yes (0.267 vs 0.148), but the midpoint was too weak a comparison. The blind guess (0.386) beats the first model.
- **Why is type accuracy only about 50%?** There are five classes and only about 400 real training clips per fold. The benchmark paper's best trained baseline is 0.471 (its training setup differs, so compare loosely). People reach 0.92.
- **Did accuracy improve?** No: 0.505 against 0.518. We chose the new type model on training clips (60.0% vs 56.8%). Its macro F1 is higher; rear-end went from almost never right to 24%, head-on from 2% to 26%.
- **Did you tune on the test set?** Each new method was chosen using only training clips, scored by models that had not trained on them. But we looked at test results many times over the project, so treat them as slightly optimistic.
- **Do train and test share cameras?** Only 6 of 1,520 test clips come from a source video that also appears in training (judged by file names).
- **Did temporal modeling help?** With ResNet-18, the proposal's backbone, a GRU did not beat averaging frames. What helped timing was a second model using dense frames and patch-level changes. We changed several things at once, so we cannot say which one did it.
- **How does location compare with the paper?** The paper's best, Molmo, scores 0.488 end to end. That is not like-for-like: Molmo was not trained on this data, while ours trained on 507 labelled real clips plus synthetic clips.
- **Did a large vision-language model help?** Qwen3-VL, with our prompt and no training, scored 0.350 on location. Mixing a little of it into a heat map changed little.
- **Can it detect whether a crash happened at all?** No. Every training clip contains a crash, so on an ordinary video it will still name a crash type.

Footage: ACCIDENT benchmark, CC BY-NC-SA 4.0 (non-commercial, with attribution).
