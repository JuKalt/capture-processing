# Validate and resume

From the Capture Processing checkout, run
`./run.sh capture-validate --subject-root PATH` to check media, baseline SMPL-X and
metrics. Add `--require media smplx smplx_confidence smplx_semantic keypoints mhr mhrfromsmplx mhrmamma
metrics semantics visualizations` for the full workflow (plus `wilor` with `--wilor-hands`), or specify only the stages
enabled for your capture. Add `--deep` to decode media and verify saved hashes
and semantic contents. The command returns nonzero for incomplete products.

Rerun the same processing command to resume. Full validation scans source and
processed pairs. Quick validation assumes source media is immutable and verifies
settings, calibration, fit and stage dependencies. Hold one writer per subject.
The lock file persists independently of ownership. A lock conflict exits with
code 75 so Device Jobs can retry it.

The standalone package namespace changes the tracked source code identity.
Before reusing caches produced by the combined repo, inspect them using
`./run.sh python -m capture_processing.tools.migrate_cache_signatures --output-root PATH`.
The tool reports by default. Apply only to a reviewable copy with known input
and model provenance until its report has been checked. Keep baseline MAMMA
intermediates, confidence outputs, semantic raw caches and the media receipts
for backfill.

For verification without licensed runtimes, use a development environment with
the `test` extra and run `python -m unittest discover -v`. The tests cover pipeline contracts and
recoverable failures. Model quality requires separate validation.

## Semantic SMPL-X refinement

The pipeline refines the confidence-filtered fit into `smpl_params_semantic.npz`
after semantic parsing. It's on by default; turn it off with `--no-semantic-refinement`.
It needs the confidence fit, semantic labels and a GPU with nvdiffrast in the
MAMMA environment. Before it, the pipeline detects Sapiens2 whole-body keypoints
in every view (`sapiens_keypoints/`) for the hand and foot step; turn that off
with `--no-sapiens-keypoints`.

Per subject, the sequence is refined in overlapping chunks of 40 frames that are
blended. Each chunk runs three steps:

1. **Limb resets.** Arm and leg segments that are flipped or twisted compared with
   MAMMA's landmarks, triangulated across cameras, are rotated back. Gradients
   can't undo such errors.
2. **Optimisation.** Pose, hands and translation are optimised against:
   - the rendered body parts compared with labelled skin and footwear;
   - the capture mask;
   - the 2D and triangulated 3D landmarks;
   - smooth corrections, without smoothing the motion itself.

   Clothing is never compared with a body part. Body shape stays fixed.
3. **Hands and feet.** With the rest of the body fixed, wrists and fingers, and
   ankles and toes, are fitted to the directions of finger and foot bones
   triangulated from the Sapiens2 keypoints. Hands and feet share this step;
   they differ only in their joints and bones. Directions do not depend on how
   far a shoe extends beyond the bare SMPL-X foot. Finger middle and end joints
   may only bend, not twist or bend backwards.

   Close-up cameras often show part of the body, or nobody once the person moves
   away. Keypoints only count where the view shows a person, away from the image
   border, on or next to the mask, and where at least three cameras agree on the
   point; this also rejects left/right swaps. Without keypoints the step is
   skipped.

   With `--wilor-hands` (off by default), the pipeline first reconstructs each
   hand in every view with [WiLoR](https://github.com/rolpotamias/WiLoR), cropped
   around its Sapiens2 hand keypoints (`wilor_hands/`). Per frame and hand, the
   views must agree on the hand's orientation; views more than 25° off are
   dropped, and the finger rotations of the rest are averaged. The step then also
   pulls the finger rotations towards this average (`--w-hand-target`, default
   20). On held-out cameras of three subjects this lowered the finger bone angle
   errors further than the keypoints alone, with the same or a better hand
   overlap with the labels; a weight of 60 fit WiLoR more closely but Sapiens2 and the labels
   worse. WiLoR and the MANO hand model are licensed for non-commercial research
   only; set them up with `scripts/setup/download_mano.sh` and
   `scripts/setup/setup_wilor_env.sh`.

An optional safety check (`--safety-tolerance` on `refine_smplx_semantic`) keeps
the confidence fit in frames that match the labels worse after refinement. It is
off by default: on subject 001 it reverted good limb resets and left single frames
behind their neighbours.

Keypoint detection takes about 17 minutes and the refinement about 50 minutes
per 250-frame, 34-camera subject on one A100. To add only these stages to an
existing subject, run
`conda run -n mamma python -m capture_processing.tools.fit_semantic_refinement --subject-root PATH`
(add `--wilor-hands` for the WiLoR step).

## Diagnose SMPL-X fits against semantic labels

To find where a SMPL-X fit is wrong, run
`conda run -n mamma python -m capture_processing.tools.diagnose_smplx_semantic --subject-root PATH`
on a GPU after semantic parsing has finished. The tool renders the fit in every
calibrated view with nvdiffrast. It compares the rendered body parts with the
fused semantic labels and the capture masks. Per frame it reports:

- the share of the rendered body that falls outside the mask;
- the share of confidently labelled skin and footwear the body doesn't cover;
- per-part agreement on visible skin;
- left/right swaps, counted as fit swaps only when most cameras agree;
- body and hand joint jitter;
- the existing landmark reprojection error.

Clothing pixels are never compared with a body part. The labels are automatic, so
disagreement shows where to look, not ground truth.

The tool writes only to `--output-dir`, by default
`outputs/smplx_semantic_diagnostics/<subject>/<fit>/`:

- `summary.md`
- `report.json`
- `views.npz` with the raw per-view counts
- `overlays/` for the worst frames. Each overlay shows the image, the rendered parts,
  the labelled parts and an error map: green = same part, magenta = different part,
  blue = uncovered skin, red = body outside the mask.

Use `--fit smplx` for the baseline fit. Use `--frame-stride` or `--cameras` for a
faster partial run. `scripts/setup/setup_mamma_env.sh` installs nvdiffrast.
