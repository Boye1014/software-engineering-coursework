"""历史记录批量管理测试：批量删除、CSV 导出与结果打包。"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import zipfile

import app as app_module


def _insert(record_id: str, *, media_type: str = "image", created_at: str = "2026-11-20 10:00:00",
            name: str = None, with_file: bool = True, sandbox=None):
    filename = f"{record_id}.jpg" if media_type == "image" else f"{record_id}.mp4"
    with sqlite3.connect(app_module.DATABASE_PATH) as connection:
        connection.execute(
            """
            INSERT INTO detections
            (id, original_name, media_type, result_filename, created_at, conf, iou,
             selected_classes, detection_count, elapsed_seconds, device, model)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                name or f"{record_id}.jpg",
                media_type,
                filename,
                created_at,
                0.25,
                0.45,
                json.dumps(["person"]),
                2,
                0.12,
                "cpu",
                "yolo11n",
            ),
        )
    if with_file and sandbox is not None:
        (sandbox / "results" / filename).write_bytes(b"fake-result")


def _count() -> int:
    with sqlite3.connect(app_module.DATABASE_PATH) as connection:
        return connection.execute("SELECT COUNT(*) FROM detections").fetchone()[0]


def test_batch_delete_removes_records_and_files(client, sandbox):
    _insert("a1", sandbox=sandbox)
    _insert("a2", sandbox=sandbox)
    _insert("a3", sandbox=sandbox)
    assert len(list((sandbox / "results").iterdir())) == 3

    response = client.post("/api/history/batch-delete", json={"ids": ["a1", "a3"]})
    body = response.get_json()

    assert response.status_code == 200
    assert body["deleted"] == 2
    assert body["missing"] == []
    assert _count() == 1
    left = {path.name for path in (sandbox / "results").iterdir()}
    assert left == {"a2.jpg"}, "被删除记录的结果文件应一并清理"


def test_batch_delete_reports_missing_ids(client, sandbox):
    _insert("b1", sandbox=sandbox)

    body = client.post(
        "/api/history/batch-delete", json={"ids": ["b1", "not-exist"]}
    ).get_json()

    assert body["deleted"] == 1
    assert body["missing"] == ["not-exist"]


def test_batch_delete_rejects_bad_payload(client):
    assert client.post("/api/history/batch-delete", json={}).status_code == 400
    assert client.post("/api/history/batch-delete", json={"ids": "x"}).status_code == 400
    too_many = {"ids": [f"id-{i}" for i in range(201)]}
    assert client.post("/api/history/batch-delete", json=too_many).status_code == 400


def test_export_csv_contains_header_and_rows(client, sandbox):
    _insert("c1", name="street-car.jpg", sandbox=sandbox)
    _insert("c2", name="indoor-cat.jpg", sandbox=sandbox)
    _insert("c3", media_type="video", name="clip.mp4", sandbox=sandbox)

    response = client.get("/api/history/export")

    assert response.status_code == 200
    assert response.headers["Content-Type"].startswith("text/csv")
    text = response.data.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[0][0] == "记录编号"
    assert len(rows) == 4, "表头 + 3 条记录"
    assert {row[1] for row in rows[1:]} == {"street-car.jpg", "indoor-cat.jpg", "clip.mp4"}


def test_export_csv_respects_filters(client, sandbox):
    _insert("d1", media_type="image", name="street-car.jpg", sandbox=sandbox)
    _insert("d2", media_type="video", name="clip.mp4", sandbox=sandbox)

    text = client.get("/api/history/export?media_type=video").data.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text)))

    assert len(rows) == 2
    assert rows[1][1] == "clip.mp4"


def test_package_zip_contains_results_and_manifest(client, sandbox):
    _insert("e1", sandbox=sandbox)
    _insert("e2", media_type="video", sandbox=sandbox)

    response = client.get("/api/history/package?ids=e1,e2")

    assert response.status_code == 200
    assert response.headers["Content-Type"] == "application/zip"
    bundle = zipfile.ZipFile(io.BytesIO(response.data))
    names = set(bundle.namelist())
    assert {"results/e1.jpg", "results/e2.mp4", "manifest.csv"} <= names
    manifest = bundle.read("manifest.csv").decode("utf-8-sig")
    assert "e1" in manifest and "e2" in manifest


def test_package_marks_missing_result_files(client, sandbox):
    _insert("f1", sandbox=sandbox, with_file=False)

    response = client.get("/api/history/package?ids=f1")

    assert response.status_code == 200
    assert response.headers["X-Missing-Files"] == "1"
    bundle = zipfile.ZipFile(io.BytesIO(response.data))
    assert set(bundle.namelist()) == {"manifest.csv"}


def test_package_without_records_returns_400(client):
    assert client.get("/api/history/package").status_code == 400
