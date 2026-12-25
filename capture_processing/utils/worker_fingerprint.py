"""Worker-local dependencies that resume signatures identify by content.

Stage signatures record the checkouts and models of the worker that produced a
stage (MAMMA, MHR, SAM 3D Body, SMPL-X). Every machine of a distributed run must
therefore report the same fingerprint: otherwise a subject finished on one
machine looks stale on another and its stages are recomputed. Capture-processing
code itself is synced by the distribution controller and not repeated here.
"""


def worker_fingerprint(args):
    """{component: identity} for the dependencies of the resume signatures."""
    from capture_processing.utils.mamma import resolve_mamma_repo
    from capture_processing.utils.mamma_additional_fit import _assets
    from capture_processing.utils.preprocessing_provenance import baseline_dependencies
    from capture_processing.utils.silhouette_metrics import (_repo_stamp, _sam_asset_stamps, options_from_pipeline,
                                                             resolve_paths)
    from capture_processing.utils.stage_cache import content_stamp
    # MAMMA baseline signature: revision, fitting code, preset, weights and body models.
    _, mamma = baseline_dependencies(args)
    mamma.pop('supplied_masks', None)  # Subject input, not a worker dependency.
    mamma.pop('adapters', None)        # Capture-processing code, synced separately.
    repo = resolve_mamma_repo(getattr(args, 'mamma_repo_path', None))
    models, matrix = _assets(repo, {})
    # Confidence and semantic fits: body models and the landmark matrix.
    refinement = {name: content_stamp(path) for name, path in (
        *((f'SMPLX_{gender}', models / 'smplx' / f'SMPLX_{gender}.npz') for gender in ('NEUTRAL', 'MALE', 'FEMALE')),
        ('landmark_matrix', matrix))}
    # SMPL-X-to-MHR conversion, MHR estimation, renderings and fit metrics.
    official, sam3d, model = resolve_paths(options_from_pipeline(args))
    return {'mamma': mamma, 'mamma_refinement': refinement, 'smplx_model': content_stamp(model),
            'mhr': _repo_stamp(official), 'sam3d_body': _repo_stamp(sam3d), 'sam3d_assets': _sam_asset_stamps()}

