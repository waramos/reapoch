# A static price mirror

1. Choose a small public repository with GitHub Pages, or any static host. The
   tracker's own repository deliberately has no scheduled workflow: nothing here
   calls a provider on a schedule until somebody sets a mirror up.
2. Copy `src/training_tracker` and `scripts/price_mirror` into that repository;
   keep the tracker's licence. Review the sources in `sources.json` and their
   redistribution terms before adding sources beyond Energinet.
3. Run `PYTHONPATH=src python scripts/price_mirror/build.py --output public`.
   The JSON source list defaults to the file beside the script; override it with
   `--sources path.json`. Publish `public` as the static root.
4. For Pages, select GitHub Actions as the Pages source and copy
   `workflow-example.yml` to that repository's `.github/workflows/` directory.
   It runs at 14:30 and 18:30 UTC (after early-afternoon Central European
   publication in both winter and summer), or by manual dispatch. Retain previous
   files between jobs; the template uses an Actions cache. A static host may
   instead retain the output folder on disk. Cache eviction can lose history.
5. Set `tt config set energy.mirror https://example.org/prices` on installations,
   using your actual published base URL. No server process or account is needed
   by installations. The host receives only requests for public files.

Budget two requests a day per zone: today and tomorrow. Complete days are skipped
on the second pass; unpublished or partial days may cause additional requests on
that pass. Every request to a provider is spaced by at least 30 seconds. Failed
requests fail the job; a day not published yet is skipped. Files are replaced
atomically and complete days are kept. The scheduled job must have a single
writer (the template serialises runs).

Energinet data uses CC BY 4.0: retain the attribution and licence in every file,
link to https://creativecommons.org/licenses/by/4.0/ when presenting the data,
and indicate changes (the tracker converts prices to per kWh and UTC intervals).
Do not imply endorsement. Commercial redistribution is permitted. The host's
storage and transfer costs depend on the host and traffic; this is an optional
service for its owner to operate, not a tracker requirement.
