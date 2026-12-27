"""Optional, write-only report export through cloud workload identity."""
import mimetypes
from pathlib import Path
from urllib.parse import urlsplit


def parse_destination(uri: str) -> tuple[str, str, str]:
    parsed = urlsplit(uri)
    parts = parsed.path.strip("/").split("/")
    if (parsed.scheme not in {"s3", "gs"} or not parsed.netloc
            or any(c in parsed.netloc for c in "@:% ")
            or parsed.query or parsed.fragment
            or not parsed.path.strip("/") or any(part in {"", ".", ".."} for part in parts)):
        raise ValueError("Use s3://bucket/prefix or gs://bucket/prefix with a nonempty prefix.")
    return parsed.scheme, parsed.netloc, "/".join(parts)


def upload_reports(run_dir: Path, uri: str, *, client=None) -> str:
    """Export flat result files to a unique run path. Manifest is uploaded last.

    No provider credentials are embedded or accepted as command-line parameters.
    Any SDK error is fatal (including a conditional-write collision).
    """
    scheme, bucket, prefix = parse_destination(uri)
    run_dir = Path(run_dir)
    manifest = run_dir / "manifest.json"
    if not manifest.is_file():
        raise ValueError("Cannot export an incomplete run without its manifest.")
    paths = sorted(p for p in run_dir.iterdir() if p.is_file() and p != manifest)
    paths.append(manifest)
    if scheme == "gs":
        if client is None:
            from google.cloud import storage
            client = storage.Client()
        bucket_handle = client.bucket(bucket)
    else:
        if client is None:
            import boto3
            client = boto3.client("s3")
    for path in paths:
        key = f"{prefix}/{run_dir.name}/{path.name}"
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if scheme == "s3":
            with path.open("rb") as stream:
                client.put_object(Bucket=bucket, Key=key, Body=stream,
                                  ContentType=content_type, IfNoneMatch="*")
        else:
            blob = bucket_handle.blob(key)
            blob.upload_from_filename(str(path), content_type=content_type,
                                      if_generation_match=0)
    return f"{scheme}://{bucket}/{prefix}/{run_dir.name}/"
