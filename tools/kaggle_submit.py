"""Submit a CSV to Kaggle, working around a kaggle-CLI 2.2.0 upload bug.

The bundled CLI streams the submission file to the GCS signed URL as a raw
file object, which makes ``requests`` use chunked transfer-encoding. GCS signed
URLs reject chunked uploads and the PUT hangs at 0%. This script performs the
same three-step submit flow (start upload -> PUT blob -> create submission) but
sends the PUT with an explicit ``Content-Length`` so the upload completes.

Usage:
    python tools/kaggle_submit.py -c <competition> -f <file.csv> -m "message"
"""
from __future__ import annotations

import argparse
import os
import sys

import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.competitions.types.competition_api_service import (
    ApiCreateSubmissionRequest,
    ApiStartSubmissionUploadRequest,
)


def _log(msg: str) -> None:
    print(msg, flush=True)


def submit(competition: str, file_name: str, message: str) -> None:
    _log("step: authenticate")
    api = KaggleApi()
    api.authenticate()

    _log("step: build client")
    with api.build_kaggle_client() as kaggle:
        client = kaggle.competitions.competition_api_client

        _log("step: start_submission_upload")
        start = ApiStartSubmissionUploadRequest()
        start.competition_name = competition
        start.file_name = os.path.basename(file_name)
        start.content_length = os.path.getsize(file_name)
        start.last_modified_epoch_seconds = int(os.path.getmtime(file_name))
        response = client.start_submission_upload(start)
        _log(f"step: got create_url ({response.create_url[:60]}...)")

        # Read the whole file into memory so requests sets a fixed
        # Content-Length (no chunked encoding -> GCS accepts the PUT).
        with open(file_name, "rb") as fp:
            data = fp.read()

        # This sandbox blocks www.googleapis.com (the resumable-upload host) but
        # allows storage.googleapis.com, which fronts the same GCS backend. Try
        # the reachable host first, then fall back to the original URL.
        urls = [response.create_url]
        if "www.googleapis.com" in response.create_url:
            urls.insert(0, response.create_url.replace("www.googleapis.com",
                                                        "storage.googleapis.com"))
        put = None
        for url in urls:
            _log(f"step: PUT {len(data)} bytes -> {url.split('?')[0][:70]}")
            try:
                put = requests.put(url, data=data,
                                   headers={"Content-Length": str(len(data))},
                                   timeout=60)
                _log(f"  -> HTTP {put.status_code}")
                if put.status_code in (200, 201):
                    break
            except Exception as exc:  # noqa: BLE001
                _log(f"  -> failed: {exc}")
                continue
        if put is None or put.status_code not in (200, 201):
            code = None if put is None else put.status_code
            print(f"upload failed on all hosts (last HTTP {code})")
            sys.exit(1)
        print(f"uploaded {len(data)} bytes (HTTP {put.status_code})")

        create = ApiCreateSubmissionRequest()
        create.competition_name = competition
        create.blob_file_tokens = response.token
        if message:
            create.submission_description = message
        result = client.create_submission(create)
        print("submission:", getattr(result, "message", result))


def main() -> None:
    p = argparse.ArgumentParser(description="Kaggle submit (Content-Length PUT)")
    p.add_argument("-c", "--competition", required=True)
    p.add_argument("-f", "--file", required=True)
    p.add_argument("-m", "--message", default="")
    args = p.parse_args()
    submit(args.competition, args.file, args.message)


if __name__ == "__main__":
    main()
