# Capture Processing

[Usage examples](examples/README.md): process one capture, run a batch, or reprocess an external dataset.

Turn a raw VCI capture into calibrated multiview media, body fits, metrics and
semantic annotations. The external reprocessing entry point accepts calibrated
observations from Multiview Data and runs the same pipeline.

![RGB capture, rough and detailed color-coded segmentation, segmentation confidence, and body fits: SMPL-X from MAMMA, SMPL-X after our refinement, and MHR.](docs/media/vci-capture-processing.gif)

*One synchronized capture: 34 color cameras, 252 frames at 25 fps (10.1 seconds). The GIF shows a 4.2-second excerpt from one camera.*

For a standalone install on Linux, run `./install.sh` with Conda on `PATH`.
See [setup](docs/setup.md) for GPU requirements, authorized models, and install
modes. If you ran the full VCI Suite installer, skip this step.

```bash
./run.sh capture-process /data/raw-captures /data/processed --workers 4
./run.sh capture-validate --subject-root /data/processed/recording
```

Run these commands from the Capture Processing checkout (or from
`capture-processing/` inside the suite). `./run.sh` uses the installed
converter Conda environment without shell activation.

The input parent contains a directory per recording with `calibration_dome.json`
and `frame_*` directories. See the [data contract](docs/schema.md). Model and
stage coverage depends on the installed environments and requested options.

To refit another dataset that Multiview Data can read (THuman4, DNA-Rendering,
DanceNet3D, TalkBody4D, 4D-DRESS, ActorsHQ or processed VCI subjects), use
`capture-reprocess`; see [the examples](examples/README.md#reprocess-part-of-a-native-dataset).
Each sequence is read through the uniform reader, staged as temporary lossless
media (undistorted where the source has distortion) and processed by the normal
VCI pipeline, so it gets the same fits and annotations as a VCI capture. The
subject manifest links imported IDs to local IDs.

Dataset notes:

- DNA-Rendering is read from its `.smc` files; set `DNA_RENDERING_SAMPLE_CODE`
  to the official sample code.
- DanceNet3D ships as videos with COLMAP calibration. Extract it once with
  `python scripts/datasets/process_dancenet3d.py <raw> <extracted> --session s4`,
  then refit `<extracted>` with `capture-reprocess dancenet3d`.
- 4D-DRESS input requires `--trusted-pickles`.
- `--dry-run` indexes every camera's frames; on large datasets combine it with `--subjects`.

GPU stages can be disabled independently, with
baseline MAMMA and fit metrics required for a completed VCI run. VCI runs also
write a confidence-filtered MAMMA fit and a semantic refinement of it
(`smpl_params_semantic.npz`, see [operations](docs/operations.md#semantic-smpl-x-refinement)).
The optional `--wilor-hands` step adds WiLoR finger poses to its hand fit; WiLoR
and MANO are non-commercial research licenses (see [setup](docs/setup.md)).
For resumable
processing and validation, see [operations](docs/operations.md). Run one
recording on a scheduler with [the job example](examples/processing-job.json).
