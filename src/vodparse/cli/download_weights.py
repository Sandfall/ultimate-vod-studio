"""Download the trained model weights from the GitHub Release into weights/.

The weights are not stored in this repository; they ship on a GitHub Release as one
archive, ``weights.zip``, holding every ``.pt`` file. This fetches that archive and
unpacks it into weights/, where the app loads the weights (see vodparse.__init__). Run
it once after cloning, before launching the app:

    python -m vodparse.cli.download_weights                  # latest release
    python -m vodparse.cli.download_weights --tag v0.9.0     # a specific release
    python -m vodparse.cli.download_weights --repo owner/name  # a fork / different repo

Releases up to v1.0.0 attached each ``.pt`` as its own asset instead of an archive. A
release with no ``weights.zip`` is still read that way, so ``--tag`` keeps working for
them.

Stdlib only: no third-party dependencies, so it works before you've installed
anything. For a private repo or to dodge GitHub's unauthenticated API rate limit,
set GITHUB_TOKEN (or pass --token).

Re-running is safe. The downloaded archive stays in weights/ beside the weights
unpacked from it: when its size still matches the release's, nothing is downloaded, and
a weight already present at the size the archive records is not rewritten. Pass --force
to download and unpack everything again. Downloads are size-verified, unpacked weights
are checksum-verified, and both are written atomically, so an interrupted run never
leaves a half-written file in place.

The GitHub Releases GET and the octet-stream asset download both go through the
shared, stdlib-only ``vodparse.github_releases`` core (also used by
``vodparse.update_check``); see that module's docstring for why this tool passes a
token and the update check never does.
"""

import argparse
import os
import shutil
import sys
import tempfile
import urllib.error
import zipfile
from pathlib import Path
from typing import IO

from vodparse import PUBLIC_REPO, github_releases
from vodparse.games import shipped_weight_files

# The public release repo whose GitHub Releases carry the weights. Override with --repo.
# Aliased from the package-level single source of truth (see vodparse.PUBLIC_REPO). This module
# uses only stdlib, but importing vodparse requires the package on the path; run via
# `python -m vodparse.cli.download_weights` (documented above) with src/ on PYTHONPATH or an
# installed package — running by file path on a bare checkout will fail.
DEFAULT_REPO = PUBLIC_REPO
_USER_AGENT = "ultimate-vod-studio-weight-fetcher"

# The release asset that holds every weight: a flat zip, one .pt per entry. One asset
# however many games the registry grows to, where one asset per weight kept lengthening
# the release page.
WEIGHTS_ARCHIVE_NAME = "weights.zip"
_WEIGHT_SUFFIX = ".pt"

# The weights the app expects in weights/ (used only to warn if a release is missing one),
# as bare filenames since the archive is flat: derived from the game registry
# (vodparse.games) rather than listed here, so a future game's weights need no edit to this
# file. logo.pt (the go/game detector) is intentionally absent: it's no longer distributed.
# The GUI always runs seek mode and never loads it; go/game CLI mode is opt-in and supplies
# its own weight.
EXPECTED = tuple(Path(f).name for f in shipped_weight_files())


def fetch_release(repo: str, tag: str | None, token: str | None) -> dict:
    """Return the release JSON (latest, or a specific tag). Exits with a clear message on failure."""
    try:
        return github_releases.fetch_release_json(repo, user_agent=_USER_AGENT, tag=tag, token=token)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            sys.exit(f"error: no {'release ' + tag if tag else 'latest release'} found for {repo!r}.\n"
                     f"       Check --repo / --tag, or confirm a release with weight assets exists.")
        if e.code in (401, 403):
            sys.exit(f"error: GitHub API returned {e.code} for {repo!r}: rate-limited or private.\n"
                     f"       Set GITHUB_TOKEN (or pass --token).")
        raise
    except urllib.error.URLError as e:
        sys.exit(f"error: could not reach GitHub ({e.reason}). Check your network.")


# --- Writing files ---------------------------------------------------------------------

def write_atomically(source: IO[bytes], dest: Path, *, expected_size: int | None) -> None:
    """Copy ``source`` to ``dest`` through a temporary file beside it, so ``dest`` is
    either the complete new file or whatever was there before, never a partial write.

    ``expected_size`` is the byte count the copy must come to; ``None`` (or 0, which a
    release asset reports when its size is unknown) skips that check. Raises ``OSError``
    on a mismatch, leaving ``dest`` untouched.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(dest.parent), suffix=".part")
    os.close(fd)
    try:
        with open(tmp, "wb") as f:
            shutil.copyfileobj(source, f)
        size = os.path.getsize(tmp)
        if expected_size and size != expected_size:
            raise OSError(f"size mismatch for {dest.name}: got {size} bytes, expected {expected_size}")
        os.replace(tmp, dest)  # atomic on the same filesystem
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def is_already_present(path: Path, expected_size: int | None) -> bool:
    """Whether ``path`` exists at ``expected_size`` bytes: the test for skipping a file
    an earlier run already wrote."""
    return path.exists() and path.stat().st_size == expected_size


def download(asset: dict, dest: Path, token: str | None) -> None:
    """Download one release asset to dest atomically, verifying the byte count."""
    # Private repos need the API asset URL + octet-stream Accept; public assets download
    # straight from browser_download_url with no auth. Pick based on whether we have a token.
    url = asset["url"] if token else asset["browser_download_url"]
    with github_releases.open_github_url(url, user_agent=_USER_AGENT,
                                         accept="application/octet-stream",
                                         token=token) as response:
        write_atomically(response, dest, expected_size=asset.get("size"))


# --- A release with the weights archive ------------------------------------------------

def is_weight_entry(entry_name: str) -> bool:
    """Whether an archive entry is a weight to unpack: a bare ``.pt`` filename.

    An entry with a directory part is refused, so no archive can write outside the
    destination directory, whatever its entry names say.
    """
    has_directory_part = "/" in entry_name or "\\" in entry_name
    return entry_name.endswith(_WEIGHT_SUFFIX) and not has_directory_part


def unpack_archive(archive_path: Path, dest_dir: Path, *, force: bool) -> int:
    """Unpack every weight in the archive into ``dest_dir``; return how many were written.

    A weight already present at the size the archive records is left alone unless
    ``force``. Each one is written atomically, and reading an entry to its end verifies
    its checksum (``zipfile`` raises ``BadZipFile`` on a mismatch).
    """
    written = 0
    with zipfile.ZipFile(archive_path) as archive:
        for entry in archive.infolist():
            if not is_weight_entry(entry.filename):
                print(f"  ignore {entry.filename}  (not a weight file)")
                continue
            dest = dest_dir / entry.filename
            if is_already_present(dest, entry.file_size) and not force:
                print(f"  skip   {dest}  (already present)")
                continue
            with archive.open(entry) as entry_bytes:
                write_atomically(entry_bytes, dest, expected_size=entry.file_size)
            print(f"  unpack {dest}  ({entry.file_size / 1e6:.1f} MB)")
            written += 1
    return written


def fetch_from_archive(archive_asset: dict, dest_dir: Path, *, force: bool, token: str | None) -> int:
    """Bring ``dest_dir`` up to date from a release's weights archive; return how many
    weights were written.

    The archive is kept in ``dest_dir`` after unpacking. A later run compares its size
    with the release's and downloads nothing when they match.
    """
    archive_path = dest_dir / WEIGHTS_ARCHIVE_NAME
    archive_size = archive_asset.get("size")
    if is_already_present(archive_path, archive_size) and not force:
        print(f"  skip   {archive_path}  (already downloaded)")
    else:
        print(f"  fetch  {WEIGHTS_ARCHIVE_NAME}  ({(archive_size or 0) / 1e6:.1f} MB) ...", flush=True)
        download(archive_asset, archive_path, token)
    try:
        return unpack_archive(archive_path, dest_dir, force=force)
    except zipfile.BadZipFile as e:
        sys.exit(f"error: {archive_path} is not a readable zip archive ({e}).\n"
                 f"       Re-run with --force to download it again.")


# --- A release up to v1.0.0: one asset per weight --------------------------------------

def fetch_loose_weights(weight_assets: list[dict], dest_dir: Path, *, force: bool,
                        token: str | None) -> int:
    """Download each ``.pt`` asset of a release that has no archive into ``dest_dir``;
    return how many were written. A weight already present at the asset's size is
    skipped unless ``force``."""
    written = 0
    for asset in weight_assets:
        dest = dest_dir / asset["name"]
        if is_already_present(dest, asset.get("size")) and not force:
            print(f"  skip   {dest}  (already present)")
            continue
        print(f"  fetch  {asset['name']}  ({asset.get('size', 0) / 1e6:.1f} MB) ...", flush=True)
        download(asset, dest, token)
        written += 1
    return written


# --- Command line ----------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download model weights from the GitHub Release into weights/.")
    ap.add_argument("--repo", default=DEFAULT_REPO, help=f"owner/name (default: {DEFAULT_REPO})")
    ap.add_argument("--tag", default=None, help="Release tag to fetch (default: the latest release)")
    ap.add_argument("--dest", default=Path("weights"), type=Path, help="Destination dir (default: weights/)")
    ap.add_argument("--force", action="store_true",
                    help="Download and unpack again even if the files are already present")
    ap.add_argument("--token", default=os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN"),
                    help="GitHub token for private repos or rate limits (or set GITHUB_TOKEN)")
    args = ap.parse_args(argv)

    release = fetch_release(args.repo, args.tag, args.token)
    assets = release.get("assets", [])
    archive_assets = [a for a in assets if a["name"] == WEIGHTS_ARCHIVE_NAME]
    loose_weight_assets = [a for a in assets if a["name"].endswith(_WEIGHT_SUFFIX)]

    print(f"Release {release.get('tag_name')} of {args.repo}")
    if archive_assets:
        written = fetch_from_archive(archive_assets[0], args.dest, force=args.force, token=args.token)
    elif loose_weight_assets:
        written = fetch_loose_weights(loose_weight_assets, args.dest, force=args.force, token=args.token)
    else:
        sys.exit(f"error: release {release.get('tag_name')!r} has no {WEIGHTS_ARCHIVE_NAME} "
                 f"and no {_WEIGHT_SUFFIX} weight assets attached.")

    print(f"\nDone; {written} weight file(s) written into {args.dest}/.")

    missing = [n for n in EXPECTED if not (args.dest / n).exists()]
    if missing:
        print(f"warning: expected weights still missing from the release: {', '.join(missing)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
