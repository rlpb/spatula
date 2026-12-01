# Security policy

## Reporting a vulnerability

Report privately through GitHub: open the repository's **Security** tab and use
**Report a vulnerability**. That creates a draft advisory only the maintainers
can see.

Please do not open a public issue for a security problem.

You can expect a first reply within 7 days. If a fix is needed, the advisory
stays private until a patched release is out, and you are credited in it
unless you ask otherwise.

## Supported versions

The latest release is supported.

## What Pancake Live does on your machine

- It runs entirely offline. The network is used once, by `setup.bat`, to
  download the Python packages listed in `app/requirements.txt` from PyPI and
  from the official PyTorch index.
- It reads frames from the webcam you select, or from a video file you choose.
  Nothing is uploaded anywhere.
- Every cooking session is recorded to `app/outputs/recordings/` on your own
  disk, so you can review it later. Delete that folder whenever you like.
- It writes a log to `app/logs/`.

## Model files

PyTorch checkpoints (`.pt`) are loaded with `torch.load`. With the pinned
PyTorch version this uses `weights_only=True`, which refuses arbitrary Python
objects, but a checkpoint is still code-adjacent data: only replace the files
in `app/assets/` with checkpoints you trust.

## Verifying a download

Release files are built only by the release workflow, from a tagged commit.
Each release lists a SHA-256 checksum for every file in `SHA256SUMS.txt`:

```bash
sha256sum -c SHA256SUMS.txt
```

Every file also carries a build-provenance attestation that names this
repository, the workflow and the commit that produced it:

```bash
gh attestation verify Pancake-Live-1.0.1-windows.zip --repo spatula-ai/spatula
```

The command exits with an error for a file this repository's release workflow
did not build. It prints nothing when its output is not a terminal, so check
the exit status.

The app is not code-signed: it is Python source started by a `.bat` file, so
Windows may show a SmartScreen notice the first time you run the script. That
notice is expected for unsigned scripts downloaded from the internet.
