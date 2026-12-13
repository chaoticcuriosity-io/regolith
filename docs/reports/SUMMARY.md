# Summary — one bullet per heading, 00 to the end

*Chaotic Curiosity | regolith series*

A skim-the-whole-repo cheat sheet: every heading from the landing page, the reports TOC, and chapters 00–07, condensed to a single bullet each. Read top to bottom and the whole arc — the failure, then the fix — should make sense. Full prose lives in each linked chapter.

---

## Landing page (`../index.md`)

- **The idea:** rovers need to see rocks, but there are almost no labeled real lunar images — so you render your own perfectly-labeled data and train on it, running the whole loop on one DGX Spark.
- **Results — the failure, then the fix:** making the *rocks* photoreal (v2) raised the synthetic score (0.815 → 0.852) but *worsened* real transfer (flood ~52% → ~83%); moving the fidelity to the *ground* (v3) fixed it — synthetic 0.887 and real flood down to 35.7%, both arrows finally pointing the same way.
- **The version table:** v1 (blobs/smooth) 0.815 & 44.0% flood → v2 (photoreal rocks/smooth) 0.852 & 72.6% → v3 (power-law rocks/cratered dark ground) 0.887 & 35.7%, all floods measured on the same 21 NASA photos.
- **The closer:** the series ends with a 1920×1080 RTX flythrough of NASA's VIPER rover crossing the v3 boulder field, hazard predictions overlaid live on its forward hazard-cam.

## Reports TOC (`README.md`)

- **How to read it:** go 00 → 07 in order; each chapter assumes the last, and the series turns on a surprising sim-to-real *failure* (photoreal rocks, v2) whose diagnosis becomes the v3 fix — read for the arc, not one trophy number.

---

## 00 — [The primer](00-primer.md)

- **The problem:** you need **semantic segmentation** (a class label on every pixel — `regolith`/`rock`/`sky`), the model exists off the shelf, but thousands of labeled lunar images to train it on do not.
- **The idea — render it yourself:** if you simulate the scene you already know what every pixel is, so labels come free from **OpenUSD** scene descriptions rendered by **NVIDIA Omniverse Replicator** — this is **synthetic data**.
- **The catch — the sim-to-real gap:** a model trained on clean renders learns the renderer's artifacts and fails on real images; **domain randomization** (wildly varying sim parameters per frame) is the standard fix, but it doesn't fully close the gap.
- **Why a DGX Spark:** the full loop needs a big GPU plus enough memory to hold Omniverse and training at once — the Spark's 128 GB unified memory does it, with the caveat that an out-of-memory event becomes a swap death-spiral, so keep ~110 GiB free.
- **What you'll build:** a 7-chapter loop — USD scene → Replicator dataset → SegFormer training → sim-to-real eval → cinematic render — documenting the step where the "obvious" improvement backfired *and* the fix it pointed to.

## 01 — [The lunar stage](01-the-lunar-stage.md)

- **The scene at a glance:** a fully procedural **OpenUSD stage** (no external assets, no network) where every prim is tagged with a **USD Semantics** class label so Replicator emits pixel-accurate masks for free.
- **The regolith ground:** a 920 m displaced **fBm heightfield** with stamped craters, shaded warm-gray at ~0.18 albedo and near-Lambertian roughness — class `regolith` (id 0).
- **The rocks (the hazard class):** ~75–115 **noise-displaced basalt boulders** (icosphere base, subdivision scaled to on-screen size, ridged "facet" displacement, smooth normals, a 12-material dark-basalt pool), each embedded in the soil — class `rock` (id 1), and deliberately rough/gray/bumpy, which matters later.
- **The sun:** a `UsdLux.DistantLight` at 17° elevation with sun-sized angular width, giving hard parallel shadows and long raking shadow lines.
- **The sky dome:** a large emissive near-black sphere (with stars) that reads as the black lunar sky — class `sky` (id 2).
- **The camera:** a rover-height `UsdGeom.Camera` at 2 m, ~62° FOV, tilted slightly down to keep near ground in frame.
- **USD Semantics — the label infrastructure:** tagging each prim at authoring time is what lets `BasicWriter` trace every pixel back to a class; canonical map is `{regolith:0, rock:1, sky:2}`, with 255 as the ignore index.
- **Reading the mask — raw vs. canonical ids:** Replicator writes its own dynamic raw ids (not the canonical map), so the stable key is the labels JSON, which `canonical_mask_from_json()` remaps to `{0,1,2,255}`.
- **The reference frames:** the validated seed-42 512×512 frame renders lit (not black) with zero unlabeled pixels — that's what a valid scene looks like.
- **The gotchas (four real ones):** the singleton colorize annotator forces two sequential passes; a closed dome occludes the sun (cut a spherical-cap hole); grazing Fresnel flare needs an unlit sky material; and `Gf.Vec3f` needs native-float casts, not numpy scalars.
- **Reproduce:** `ssh spark` Isaac-Sim container renders one validation frame (~160 s cold, ~21 s warm with a persistent shader cache).
- **Takeaway:** a USD stage is a semantically-tagged prim hierarchy of five parts (ground, rocks, sun, dome, camera) that yields free pixel-accurate labels.

## 02 — [Domain randomization](02-domain-randomization.md)

- **Why domain randomization bridges the gap:** varying *appearance* (not the task) every frame stops the model memorizing renderer cues and forces it onto the geometry/tone relationships that hold in the real world too.
- **The architecture:** a params-driven scene builder plus `sample_params(rng, cfg)` that draws a fresh JSON-recorded params dict per frame from a YAML config.
- **The DR knobs:** documented ranges for lighting, surface, rock geometry, rock appearance, camera, and sky — each bound chosen for physical plausibility.
- **Two real caveats:** sun azimuth is constrained to [100°,260°] (a full sweep put the dome hole in-frame and created unlabeled pixels), and RGB is DLSS-upscaled from ~256² while masks stay exact at 512².
- **The no-DR ablation control (`train_nodr`):** 750 frames with appearance frozen but content still varying — the control that proves DR does something.
- **The domain-gap test set (`test_photoreal`):** 300 held-out frames with every knob shifted into unseen ranges — the generalization stress test.
- **The gallery:** twelve DR frames show the same rock-vs-regolith-vs-sky problem under wildly varied sun, albedo, rock density, and camera height.
- **The rock fraction problem:** rock is only ~1–8% of pixels, so the loss must up-weight it or the model just predicts "regolith everywhere."
- **The full dataset:** 2,550 frames total (1,500 DR + 750 no-DR + 300 test), generated at ~1.5–1.7 s/frame, living on the Spark not git.
- **Reproduce:** `ssh spark` chains all three splits in one detached Isaac container.
- **Takeaway:** DR randomizes appearance while holding the task fixed; the no-DR control and unseen-domain test set are the honest comparisons for chapter 04.

## 03 — [Training the model](03-training.md)

- **What "training" means — fine-tuning, not from scratch:** start from an ImageNet-pretrained **SegFormer-B0** MiT encoder (**transfer learning**) and bolt on a fresh 3-class decode head.
- **The rare-class problem:** because rock is 1–8% of pixels, plain cross-entropy ignores it, so **class-weighted cross-entropy** makes a rock pixel cost ~13× a regolith pixel, and **rock-IoU** (not accuracy) picks the best checkpoint.
- **The training configuration:** every run is identical (AdamW lr 6e-5, batch 8, seed 0, `test_photoreal` as the validation set) so the *only* variable is the training data.
- **The honest ablation — hold dataset size constant:** compare `dr_750` vs `nodr_750` (both 750 frames) to isolate DR from data-size, since 1500-vs-750 would confound the two.
- **Results:** rock-IoU 0.8025 (no-DR) → 0.8486 (DR, size-matched) → 0.8521 (DR, 1500); size-matched DR adds **+0.046**, doubling the data adds only +0.004 (saturated).
- **Why the DR gain shrank — the floor came up:** realistic basalt geometry is a richer signal, so even the no-DR baseline generalizes well (0.689 → 0.8025), leaving DR less brittleness to fix — fidelity and DR are partly redundant levers.
- **The caveat that matters — still synthetic:** 0.8521 is synthetic→synthetic transfer; a model that learned "rough gray bumpy = rock" scores well here but is primed to over-fire on real regolith, which chapter 04 tests.
- **Reproduce:** three `ssh spark` training runs writing `best.pt` + metrics per run.
- **Takeaway:** DR adds +0.046 rock-IoU at matched size to a 0.8521 ceiling, but the higher synthetic score does not by itself predict real-world behavior.

## 04 — [Sim-to-real](04-sim-to-real.md)

- **What "sim-to-real" actually means:** the model can't tell real physics (occlusion, shadow, horizon) from renderer artifacts (texture statistics, pure-black sky) and fits both, so the gap appears when the artifacts stop holding.
- **The synthetic ceiling, reproduced:** the deployed checkpoint re-scores **0.8520 rock-IoU** on `test_photoreal`, confirming the inference path is faithful.
- **The real images:** 7 public-domain Apollo photos chosen to match the training viewpoint, with **no ground truth**, so the evaluation is strictly qualitative (colored overlays), never a fabricated IoU.
- **The finding — it floods:** the model paints **~83% of every real frame "rock"** and only ~4% regolith, up from ~52% in the crude v1 build.
- **Why — the realism collapsed the boundary:** photoreal rocks share the exact rough/gray/bumpy texture of real regolith, so the model's learned cue ("rough gray = rock") misfires across the whole soil.
- **Did DR help on real? No, it hurt:** `dr_1500` predicts *more* false rock than the no-DR control on all seven frames — DR amplifies whatever the model treats as invariant, and here that invariant was the bug.
- **The new artifact — a "rock-cloud" in the sky:** false rock billows up off bright horizons into the black sky, eating pixels the model should call sky.
- **What still (barely) works:** large real boulders do fire the hazard class, and clean black-sky boundaries mostly hold — but a true detection carries no information when *everything* is called rock.
- **The honest verdict:** making the rocks photoreal raised every synthetic score and made real transfer *worse* — higher fidelity and higher benchmark were anti-correlated with what actually mattered.
- **Reproduce:** `ssh spark` runs the synthetic ceiling and side-by-side real overlays for both checkpoints.
- **Takeaway:** synthetic metrics can mislead; the only way to know is to test on real data, and it told the opposite of what the score promised.

## 05 — [The render](05-the-render.md)

- **Why in-distribution is the honest choice:** the hero scene's parameters all fall inside the training ranges, so this shows the model's best-case ceiling (0.852), not the chapter-04 flood.
- **The scene (`build_lunar_stage(seed=7, HERO_PARAMS)`):** a hand-picked but in-distribution boulder field with a 252-pose slow dolly-in, along which predicted rock fraction honestly climbs ~5% → ~9% as boulders fill frame.
- **RTX rendering:** `RayTracedLighting` at 1920×1080, 48 subframes, ~2.4 s/frame, in a three-stage render → overlay → assemble pipeline.
- **The hard part — why BasicWriter wrote black frames:** `BasicWriter` captures before DLSS/auto-exposure converge; the fix is to read the `LdrColor` annotator directly and drive convergence with sustained real camera motion, skip-saving until lit.
- **The hazard overlay:** the same `dr_1500` checkpoint runs live on each of 142 lit frames — rock tinted red with an outline, regolith light green, sky untouched — averaging ~6.9% predicted rock.
- **Why the overlay is clean, and the honest asterisk:** it's clean *because the ground is synthetic* (the smooth heightfield the model learned to separate from rock); on real film the soil's texture is what collapses the boundary, so a clean render is not proof of real-world readiness.
- **Reproduce:** `ssh spark` three-stage pipeline (never force-kill mid shader-compile — it leaves a stale cache lock).
- **Takeaway:** in-distribution vs out-of-distribution drives overlay quality more than model quality; this is the flattering best case, chapter 04 was the reality check.

## 06 — [Rock fidelity: an evolution](06-rock-fidelity.md)

- **Before and after — the geometry:** v1 was smooth low-poly icospheres (gray "eggs"); v2 rebuilt them as noise-displaced basalt with size-scaled subdivision, ridged facets, smooth normals, and a dark-basalt material pool — a large *visual* improvement that turns out to be the problem.
- **What it did to the synthetic numbers:** every score rose (no-DR 0.689 → 0.8025, deployed 0.815 → 0.852) — a synthetic benchmark alone would call the upgrade a clear win.
- **What it did to the real numbers:** synthetic ↑ (0.815 → 0.852) but real Apollo flood ↑ the wrong way (~52% → ~83% rock, ~4% regolith), and DR flipped from reducing false rock to increasing it.
- **The lesson:** **higher fidelity and a higher synthetic score did not buy better real transfer — they cost it**, because the texture that made rocks look real is the same texture that defines real regolith.
- **What you've built:** the turning point, not the end — the diagnosis ("realism on the wrong surface") becomes the v3 hypothesis, and the loop provably runs end-to-end on one machine, twice over.
- **Takeaway:** synthetic metrics can mislead, base fidelity and DR interact, and naive realism can backfire — so you must test on real data.

## 07 — [Realistic ground: the sim-to-real lever](07-realistic-ground.md)

- **The hypothesis the failure handed us:** the model fits whatever the renderer makes *consistently different* between rock and ground; v2's only difference was texture (rough rocks, smooth ground), so make the **ground** rough too and the texture shortcut disappears.
- **What changed in the scene:** a dark (albedo ~0.08–0.12), cratered, displaced, normal-mapped regolith floor; **power-law rock sizes**; harsh low-angle lighting; and NASA's **VIPER** rover for the render — all moving fidelity onto the surface and its lighting.
- **The results:** synthetic rock-IoU rose to **0.887** and the real flood **dropped to 35.7%** (vs v2's 0.852 / 72.6% and v1's 0.815 / 44.0%), all measured the same way on the same 21 NASA photos — for the first time both arrows point the same way.
- **Why the flood dropped:** with both rock and ground rough, "rough gray = rock" no longer separates the classes, so the model is forced onto **shape, cast shadow, and scale** — cues that are real and transfer to Apollo film.
- **Domain randomization helps again:** DR now *reduces* the real flood (39.7% → 35.7%) instead of worsening it, the sign that the amplified invariant is finally a good one.
- **The honest outlier:** the low-contrast Apollo 11 Tranquility wide panorama still floods ~71% (no strong shadows or discrete objects to grab); v3 improves but doesn't solve it, and real labeled imagery in the loop is still the only full fix.
- **A sidebar — the descriptor leak:** an RTX resource-descriptor leak was defeated not by chasing it but by a chunked, fresh-container generator that resets the pool between batches and resumes from the last frame, with zero data loss.
- **The render — the loop, closed:** a 1920×1080 VIPER forward-hazard-cam flythrough with the live `dr_1500` overlay; still in-distribution (the flattering view), but now *backed* by a real-photo number that finally moved the right way.
- **Reproduce:** `ssh spark` runs the full v3 retrain + 21-photo eval pipeline, identical hyperparameters to v1/v2 with only the dataset changed.
- **Takeaway:** the v2 failure pointed to its own fix — moving fidelity to the ground removed the shortcut, forced an honest cue, and improved both synthetic and real numbers; the whole loop runs on one Spark, three versions deep, each failure feeding the next design.
