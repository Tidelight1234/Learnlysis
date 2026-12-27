# Learnlysis development and releases

This repository publishes the PySide6 v5 application. The local PyQt5 edition,
other app variants, private runtime data, archives and credentials are not part
of this release pipeline.

## Branch policy

- `main`: reviewed, tested, release-ready code. Do not develop directly here.
- `feature/<topic>`: a new feature (for example, `feature/multi-video-sync`).
- `fix/<topic>`: a bug fix (for example, `fix/windows-packaging`).
- `release/<version>`: optional for a longer stabilization or maintenance period;
  a solo developer can usually release directly from `main` using a version tag.

Open a pull request against `main` and squash merge only after the required
Windows and both macOS build jobs succeed. In GitHub Settings > Rules > Rulesets,
protect `main` with Require a pull request, required status checks (select the
actual Windows and two macOS job names after a successful PR), Block force
pushes, Restrict deletions and Require linear history. If working alone, set
required approvals to zero; use one independent reviewer when collaborating.
Do not enable a rule requiring approvals that the only maintainer cannot supply.

## Release a version

1. Set `APP_VERSION` in `v5/src/config.py` and merge the version changes into
   `main` after validation.
2. From a clean and up-to-date local clone, create and push an annotated tag:

   ```sh
   git switch main
   git pull --ff-only origin main
   git tag -a v5.1.1 -m "Learnlysis 5.1.1"
   git push origin v5.1.1
   ```

   Replace the example version with your real version. The tag must point to an
   ancestor of `main` and match `APP_VERSION`; a suffix such as `-rc.1` is
   allowed for a prerelease.
3. `Build release packages` runs the existing native Windows and macOS build
   workflows. After all three succeed, it creates or completes a GitHub draft
   release with the ZIPs and `SHA256SUMS.txt`.
4. Test the resulting packages on the target systems, review the actual bundled
   third-party notices and signatures, then publish the draft in Releases. The
   workflow will not overwrite an existing published release or an existing
   draft asset with different bytes.

The Windows ZIP contains the executable and its required `_internal` directory.
The macOS ZIP contains the `.app` bundle and preserves its filesystem metadata.
Do not distribute an isolated executable from an onedir package. Native builds
are not a substitute for code-signing, notarization or a real-device smoke test.

## Repository hygiene

Keep source, dependency declarations, platform build scripts, tests and legal
notices in Git. Keep environments, build/stage/dist outputs and private runtime
data outside Git history. The existing tracked `v5/dist/Learnlysis` is a legacy
binary distribution: after verifying a Release asset can replace it, remove it
from the Git index in a separate reviewed change (`git rm -r --cached v5/dist`),
update `.gitignore` and README, and preserve the files on disk. Do not rewrite
published history or delete runtime data as part of a routine cleanup.
