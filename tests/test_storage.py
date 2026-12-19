import io
from datetime import datetime, timezone

import pytest

from researchreadernerd.storage import LocalStorage, S3Storage


class FakeS3:
    """Just enough of boto3's S3 client for S3Storage."""

    class exceptions:
        class NoSuchKey(Exception):
            pass

    def __init__(self):
        self.objects = {}

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise self.exceptions.NoSuchKey()
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def put_object(self, Bucket, Key, Body, ContentType):
        self.objects[(Bucket, Key)] = Body

    def get_paginator(self, name):
        fake = self

        class Paginator:
            def paginate(self, Bucket, Prefix):
                when = datetime(2026, 10, 24, tzinfo=timezone.utc)
                yield {"Contents": [{"Key": k, "LastModified": when} for (b, k) in fake.objects if b == Bucket and k.startswith(Prefix)]}

        return Paginator()


@pytest.fixture(params=["local", "s3"])
def storage(request, tmp_path):
    if request.param == "local":
        return LocalStorage(tmp_path / "store")
    return S3Storage("bucket", "rrn", client=FakeS3())


def test_round_trip_and_listing(storage):
    assert storage.read_text("a.json") is None
    storage.write_text("a.json", "{}")
    storage.write_bytes("uploads/x.pdf", b"%PDF")
    assert storage.read_text("a.json") == "{}"
    assert storage.read_bytes("uploads/x.pdf") == b"%PDF"
    assert sorted(k for k, _ in storage.list("")) == ["a.json", "uploads/x.pdf"]
    assert [k for k, _ in storage.list("uploads/")] == ["uploads/x.pdf"]
    assert storage.list("missing/") == []


def test_local_storage_refuses_paths_outside_its_folder(tmp_path):
    with pytest.raises(ValueError):
        LocalStorage(tmp_path / "store").write_text("../escape.txt", "x")


def test_listing_a_folder_does_not_match_a_sibling_with_the_same_prefix(storage):
    # list() takes a folder, with or without the trailing slash: "uploads"
    # must not also return "uploads2/..." on either backend.
    storage.write_bytes("uploads/x.pdf", b"%PDF")
    storage.write_bytes("uploads2/y.pdf", b"%PDF")
    assert [k for k, _ in storage.list("uploads")] == ["uploads/x.pdf"]
    assert [k for k, _ in storage.list("uploads/")] == ["uploads/x.pdf"]


def test_s3_listing_skips_folder_marker_objects():
    # The S3 console (and some sync tools) leave zero-byte "folder/" objects;
    # they are not files and must not be listed as keys.
    fake = FakeS3()
    storage = S3Storage("bucket", "rrn", client=fake)
    storage.write_bytes("uploads/", b"")
    storage.write_bytes("uploads/x.pdf", b"%PDF")
    assert [k for k, _ in storage.list("")] == ["uploads/x.pdf"]
    assert [k for k, _ in storage.list("uploads")] == ["uploads/x.pdf"]


def test_local_listing_skips_symlinks_that_point_outside_the_folder(tmp_path):
    # read_bytes refuses a key that resolves outside the storage folder, so
    # list() must not hand back such a key in the first place.
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    storage = LocalStorage(tmp_path / "store")
    storage.write_text("real.json", "{}")
    (tmp_path / "store" / "link.json").symlink_to(outside)
    assert [k for k, _ in storage.list("")] == ["real.json"]
