"""视频检测的异步任务测试：提交、进度轮询、产出与失败分支。"""

from __future__ import annotations

import time

import app as app_module
from conftest import MODEL_SELF_4


def _submit(client, clip, **form):
    with open(clip, "rb") as handle:
        data = {"file": (handle, "clip.mp4")}
        for key, value in form.items():
            data[key] = value
        return client.post("/api/detect", data=data, content_type="multipart/form-data")


def test_video_submission_is_accepted(client, short_clip):
    response = _submit(client, short_clip, conf="0.4")
    assert response.status_code == 202, "视频任务应立即返回 202 而不是阻塞等待"
    payload = response.get_json()
    # 单工作线程可能在本机立即取走任务，queued 与 processing 都属正常
    assert payload["status"] in {"queued", "processing"}
    assert payload["job_id"]
    assert payload["media_type"] == "video"
    if payload["status"] == "queued":
        assert payload["progress"] == 0


def test_video_job_completes(client, short_clip, wait_job):
    job_id = _submit(client, short_clip, conf="0.4").get_json()["job_id"]
    final = wait_job(job_id)

    assert final["status"] == "complete", final.get("error")
    assert final["progress"] == 100
    assert final["processed_frames"] >= 1
    # 部分 mp4 的帧数元数据与实际可读帧会有 ±1 的偏差
    if final["total_frames"]:
        assert abs(final["processed_frames"] - final["total_frames"]) <= 2
    assert final["detection_count"] >= 0
    assert final["result_url"].endswith(".mp4")
    assert final["elapsed_seconds"] >= 0


def test_video_result_is_playable(client, short_clip, wait_job, tmp_path):
    job_id = _submit(client, short_clip, conf="0.4").get_json()["job_id"]
    final = wait_job(job_id)

    media = client.get(final["result_url"])
    assert media.status_code == 200
    assert len(media.data) > 1000, "输出视频不应为空文件"

    download = client.get(final["download_url"])
    assert download.status_code == 200
    assert "attachment" in download.headers["Content-Disposition"]

    # 结果视频必须是浏览器能解码的 H.264；mp4v(mpeg4) 会让 Chrome 只放声音不出画面
    import subprocess
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    result_file = tmp_path / "result.mp4"
    result_file.write_bytes(media.data)
    probe = subprocess.run([ffmpeg, "-hide_banner", "-i", str(result_file)],
                           capture_output=True, text=True, encoding="utf-8", errors="ignore")
    assert "Video: h264" in probe.stderr, "结果视频须为 H.264 编码（浏览器可播放）"

    frame = tmp_path / "frame.png"
    decode = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                             "-i", str(result_file), "-frames:v", "1", str(frame)],
                            capture_output=True, text=True)
    assert decode.returncode == 0 and frame.stat().st_size > 1000, "结果视频应能解出画面"


def test_video_progress_is_monotonic(client, short_clip):
    job_id = _submit(client, short_clip, conf="0.4").get_json()["job_id"]

    seen = []
    deadline = time.time() + 120
    while time.time() < deadline:
        payload = client.get(f"/api/detect/{job_id}").get_json()
        seen.append(payload["progress"])
        if payload["status"] in {"complete", "error"}:
            break
        time.sleep(0.2)

    assert seen == sorted(seen), f"进度必须单调不减，实际 {seen}"
    assert all(0 <= value <= 100 for value in seen)


def test_video_job_with_class_filter(client, short_clip, wait_job):
    job_id = _submit(client, short_clip, conf="0.3", classes=["0"]).get_json()["job_id"]
    final = wait_job(job_id)
    assert final["status"] == "complete"
    assert final["selected_classes"] == ["person"]


def test_video_job_with_self_trained_model(client, short_clip, wait_job):
    job_id = _submit(
        client, short_clip, conf="0.35", model=MODEL_SELF_4
    ).get_json()["job_id"]
    final = wait_job(job_id)
    assert final["status"] == "complete"
    assert final["model_id"] == MODEL_SELF_4


def test_video_rejects_unknown_model(client, short_clip):
    response = _submit(client, short_clip, model="../../app.py")
    assert response.status_code == 400


def test_video_upload_temp_file_removed(sandbox, client, short_clip, wait_job):
    job_id = _submit(client, short_clip, conf="0.4").get_json()["job_id"]
    wait_job(job_id)
    assert list((sandbox / "uploads").iterdir()) == []


def test_corrupt_video_reports_error(client, post_raw):
    """扩展名合法但内容不是视频：任务应进入 error，且不留下结果文件。"""
    response = post_raw(b"not-a-real-video" * 100, "broken.mp4", conf="0.3")
    assert response.status_code == 202
    job_id = response.get_json()["job_id"]

    deadline = time.time() + 60
    payload = {}
    while time.time() < deadline:
        payload = client.get(f"/api/detect/{job_id}").get_json()
        if payload["status"] in {"complete", "error"}:
            break
        time.sleep(0.3)

    assert payload["status"] == "error"
    assert payload["error"]


def test_jobs_registry_is_cleared_between_tests():
    with app_module.JOBS_LOCK:
        assert app_module.JOBS == {}


def test_video_queue_runs_one_job_at_a_time(client, short_clip):
    """并发提交多个视频时，任何时刻最多只有一个任务处于 processing。

    这条用例不依赖提交瞬间的状态，而是对“单工作线程串行”这一设计约束做
    不变量检查：轮询期间反复采样，processing 的任务数不得大于 1。
    """
    job_ids = [
        _submit(client, short_clip, conf="0.5").get_json()["job_id"] for _ in range(3)
    ]

    max_processing = 0
    for _ in range(40):
        statuses = [
            client.get(f"/api/detect/{job_id}").get_json().get("status")
            for job_id in job_ids
        ]
        max_processing = max(max_processing, statuses.count("processing"))
        if all(status in {"complete", "error"} for status in statuses):
            break
        time.sleep(0.3)

    assert max_processing <= 1, "同一时刻不应有多个视频任务并行处理"
    final = [client.get(f"/api/detect/{job_id}").get_json()["status"] for job_id in job_ids]
    assert final.count("complete") >= 1
