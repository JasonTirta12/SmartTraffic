from __future__ import annotations

import tempfile
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from traffic.pipeline import TrafficProcessor, VEHICLE_CLASSES
from traffic.storage import TrafficStore

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
STORE = TrafficStore(DATA_DIR / "smarttraffic.sqlite3")

st.set_page_config(page_title="SmartTraffic CV", page_icon="🚦", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: #0b1220; color: #e5edf7; }
    [data-testid="stSidebar"] { background: #111b2d; }
    [data-testid="stMetric"] {
        background: #121e31; border: 1px solid #22314a; padding: 16px;
        border-radius: 12px;
    }
    .block-container { padding-top: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🚦 SmartTraffic CV")
st.caption("Real-time traffic analytics · YOLO + ByteTrack · Local SQLite")

with st.sidebar:
    st.header("Konfigurasi")
    source_type = st.selectbox("Sumber video", ["Klip lokal", "Unggah video", "Webcam", "RTSP"])
    source_label = "camera"
    uploaded_file = None
    if source_type == "Klip lokal":
        clips = sorted([*(ROOT / "video").rglob("*.avi"), *(ROOT / "video").rglob("*.mp4")])
        if clips:
            selected_clip = st.selectbox("Pilih klip", clips, format_func=lambda path: path.name)
            source = str(selected_clip)
            source_label = selected_clip.name
        else:
            st.warning("Folder video/ belum memiliki klip .avi atau .mp4.")
            source = ""
    elif source_type == "Unggah video":
        uploaded_file = st.file_uploader("Pilih video", type=["mp4", "avi"])
        source = ""
    elif source_type == "Webcam":
        source = 0
        source_label = "webcam:0"
    else:
        source = st.text_input("URL RTSP", placeholder="rtsp://camera-address/stream")
        source_label = "RTSP camera"

    model_path = st.text_input("Model YOLO", value="yolo11n.pt")
    confidence = st.slider("Confidence minimum", 0.1, 0.9, 0.35, 0.05)
    tripwire = st.slider("Posisi garis hitung (% tinggi)", 10, 90, 60, 1) / 100
    direction_label = st.selectbox(
        "Arah lalu lintas resmi", ["Kanan", "Kiri", "Atas", "Bawah"]
    )
    expected_direction = {
        "Kanan": (1.0, 0.0),
        "Kiri": (-1.0, 0.0),
        "Atas": (0.0, -1.0),
        "Bawah": (0.0, 1.0),
    }[direction_label]
    with st.expander("🚦 Lampu merah persimpangan"):
        light_choice = st.selectbox(
            "Status lampu",
            ["Nonaktif", "Otomatis (deteksi warna)", "Manual: Merah", "Manual: Kuning", "Manual: Hijau"],
        )
        light_mode = {
            "Nonaktif": "off",
            "Otomatis (deteksi warna)": "auto",
            "Manual: Merah": "red",
            "Manual: Kuning": "yellow",
            "Manual: Hijau": "green",
        }[light_choice]
        stop_line = st.slider("Posisi garis berhenti (% tinggi)", 10, 95, 75, 1) / 100
        light_roi = (0.0, 0.0, 0.2, 0.2)
        if light_mode == "auto":
            st.caption("Area lampu lalu lintas di kamera (% lebar/tinggi)")
            lx = st.slider("Lebar area", 0, 100, (0, 20))
            ly = st.slider("Tinggi area", 0, 100, (0, 20))
            light_roi = (lx[0] / 100, ly[0] / 100, max(lx[1], lx[0] + 1) / 100, max(ly[1], ly[0] + 1) / 100)
        st.caption(
            "Pelanggaran dicatat saat kendaraan melewati garis berhenti searah "
            "'Arah lalu lintas resmi' ketika lampu merah."
        )
    max_frames = st.number_input(
        "Maksimum frame (0 = sampai selesai)", min_value=0, value=900, step=100
    )
    run = st.button("▶ Mulai analisis", type="primary", use_container_width=True)

overview, live, congestion_tab, violations = st.tabs(
    ["Ringkasan", "Analisis video", "Kemacetan", "Pelanggaran"]
)

with overview:
    _, reset_column = st.columns([5, 1])
    with reset_column:
        if st.button("🗑️ Reset data", key="reset_data"):
            st.session_state["confirm_reset_data"] = True

    if st.session_state.get("confirm_reset_data", False):
        st.warning(
            "Reset akan menghapus semua hitungan, pelanggaran, dan snapshot bukti. "
            "Tindakan ini tidak dapat dibatalkan."
        )
        confirm_column, cancel_column, _ = st.columns([1, 1, 4])
        with confirm_column:
            confirm_reset = st.button(
                "Ya, reset data", type="primary", key="confirm_reset_data_button"
            )
        with cancel_column:
            cancel_reset = st.button("Batal", key="cancel_reset_data_button")

        if confirm_reset:
            snapshot_paths = STORE.clear_events()
            removed_snapshots = 0
            failed_snapshots: list[str] = []
            snapshot_directory = SNAPSHOT_DIR.resolve()
            for snapshot_path in snapshot_paths:
                path = (ROOT / snapshot_path).resolve()
                if path.parent != snapshot_directory:
                    failed_snapshots.append(snapshot_path)
                    continue
                try:
                    path.unlink(missing_ok=True)
                    removed_snapshots += 1
                except OSError:
                    failed_snapshots.append(snapshot_path)

            st.session_state["confirm_reset_data"] = False
            st.success(
                f"Data berhasil direset. {len(snapshot_paths)} catatan dan "
                f"{removed_snapshots} snapshot dihapus."
            )
            if failed_snapshots:
                st.error(
                    "Sebagian snapshot tidak dapat dihapus: "
                    + ", ".join(failed_snapshots)
                )
            st.rerun()
        if cancel_reset:
            st.session_state["confirm_reset_data"] = False
            st.rerun()

    summary_rows = STORE.event_summary()
    summary = pd.DataFrame(
        [dict(row) for row in summary_rows],
        columns=["vehicle_class", "event_type", "total"],
    )
    total_count = (
        int(summary.loc[summary["event_type"] == "count", "total"].sum())
        if not summary.empty
        else 0
    )
    total_violations = (
        int(summary.loc[summary["event_type"] == "wrong_way", "total"].sum())
        if not summary.empty
        else 0
    )
    total_red_light = (
        int(summary.loc[summary["event_type"] == "red_light", "total"].sum())
        if not summary.empty
        else 0
    )
    total_congestion = (
        int(summary.loc[summary["event_type"] == "congestion", "total"].sum())
        if not summary.empty
        else 0
    )
    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Kendaraan melewati garis", total_count)
    metric2.metric("Pelanggaran lawan arah", total_violations)
    metric3.metric("Terobos lampu merah", total_red_light)
    metric4.metric("Kejadian kemacetan", total_congestion)
    st.subheader("Volume kendaraan tersimpan")
    if not summary.empty and (summary["event_type"] == "count").any():
        chart_data = (
            summary.loc[summary["event_type"] == "count"]
            .set_index("vehicle_class")[["total"]]
            .reindex(VEHICLE_CLASSES, fill_value=0)
        )
        st.bar_chart(chart_data)
    else:
        st.info("Belum ada data hitungan. Jalankan analisis video untuk mulai mengisi statistik.")

    daily_rows = STORE.daily_counts()
    hourly_rows = STORE.hourly_counts()
    daily_column, hourly_column = st.columns(2)
    with daily_column:
        st.subheader("Rekap harian")
        if daily_rows:
            daily_data = pd.DataFrame([dict(row) for row in daily_rows]).set_index("day")
            st.line_chart(daily_data)
        else:
            st.caption("Belum ada hitungan kendaraan.")
    with hourly_column:
        st.subheader("Rekap per jam")
        if hourly_rows:
            hourly_data = pd.DataFrame([dict(row) for row in hourly_rows])
            hourly_data["hour"] = pd.to_datetime(hourly_data["hour"])
            hourly_data = hourly_data.set_index("hour")
            st.bar_chart(hourly_data)
        else:
            st.caption("Belum ada hitungan kendaraan.")

with live:
    st.subheader("Live feed / pemrosesan klip")
    if run:
        actual_source = source
        temporary_path: Path | None = None
        if source_type == "Unggah video":
            if uploaded_file is None:
                st.error("Unggah file video terlebih dahulu.")
                st.stop()
            suffix = Path(uploaded_file.name).suffix.lower()
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary_file:
                temporary_file.write(uploaded_file.getbuffer())
                temporary_path = Path(temporary_file.name)
            actual_source = str(temporary_path)
            source_label = uploaded_file.name
        if source_type == "RTSP" and not source.strip():
            st.error("Masukkan URL RTSP terlebih dahulu.")
            st.stop()
        if source_type == "Klip lokal" and not source:
            st.error("Pilih klip video yang tersedia.")
            st.stop()

        capture = cv2.VideoCapture(actual_source)
        if not capture.isOpened():
            capture.release()
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            st.error("Video tidak dapat dibuka. Periksa file, webcam, atau URL RTSP.")
            st.stop()

        try:
            processor = TrafficProcessor(
                model_path,
                confidence,
                tripwire,
                expected_direction,
                stop_line_y=stop_line,
                light_mode=light_mode,
                light_roi=light_roi,
            )
            session_id = uuid.uuid4().hex
            frame_placeholder = st.empty()
            count_placeholder = st.empty()
            status_column, light_column = st.columns(2)
            congestion_placeholder = status_column.empty()
            light_placeholder = light_column.empty()
            status = st.empty()
            frame_number = 0
            SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
            while True:
                success, frame = capture.read()
                if not success:
                    break
                annotated, events, inference_ms = processor.process(frame)
                for event in events:
                    snapshot_path: str | None = None
                    occurred_at = datetime.now().astimezone().isoformat(timespec="seconds")
                    if event.event_type in ("wrong_way", "red_light"):
                        filename = f"{session_id}_{event.track_id}_{frame_number}.jpg"
                        destination = SNAPSHOT_DIR / filename
                        if not cv2.imwrite(str(destination), annotated):
                            raise OSError(f"Could not save violation snapshot: {destination}")
                        snapshot_path = str(destination.relative_to(ROOT))
                    STORE.record_event(
                        session_id, occurred_at, source_label, event, snapshot_path
                    )
                frame_placeholder.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    channels="RGB",
                    use_container_width=True,
                )
                count_placeholder.write(
                    " · ".join(
                        f"**{name.title()}:** {processor.counts[name]}"
                        for name in VEHICLE_CLASSES
                    )
                )
                congestion_placeholder.metric(
                    "Kondisi lalu lintas", processor.congestion_level.upper()
                )
                if light_mode != "off":
                    light_placeholder.metric("Lampu", processor.light_state.upper())
                status.caption(
                    f"Frame {frame_number + 1} · inferensi {inference_ms:.1f} ms"
                )
                frame_number += 1
                if max_frames and frame_number >= max_frames:
                    break
            if frame_number == 0:
                st.warning("Tidak ada frame yang berhasil dibaca dari sumber video.")
            else:
                st.success(f"Analisis selesai: {frame_number} frame diproses.")
        finally:
            capture.release()
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

with congestion_tab:
    st.subheader("Riwayat kemacetan")
    st.caption(
        "Status dihitung dari jumlah kendaraan, kecepatan rata-rata, dan okupansi jalan "
        "(lancar / padat / macet), dihaluskan beberapa frame. Peristiwa dicatat saat "
        "kondisi berubah menjadi padat atau macet."
    )
    congestion_rows = STORE.congestion_history()
    if congestion_rows:
        history = pd.DataFrame([dict(row) for row in congestion_rows]).rename(
            columns={"occurred_at": "Waktu", "source": "Sumber", "level": "Tingkat"}
        )
        st.dataframe(history, use_container_width=True, hide_index=True)
    else:
        st.info("Belum ada kemacetan tercatat.")

with violations:
    st.subheader("Bukti pelanggaran (lawan arah & lampu merah)")
    violation_rows = STORE.recent_violations()
    if not violation_rows:
        st.info("Belum ada pelanggaran yang tercatat.")
    else:
        for row in violation_rows:
            left, right = st.columns([1, 2])
            if row["snapshot_path"] and (ROOT / row["snapshot_path"]).is_file():
                left.image(str(ROOT / row["snapshot_path"]), use_container_width=True)
            else:
                left.caption("Snapshot tidak tersedia")
            right.markdown(
                f"**{'Terobos lampu merah' if row['event_type'] == 'red_light' else 'Lawan arah'}"
                f" · {row['vehicle_class'].title()} · ID {row['track_id']}**  \n"
                f"Waktu: {row['occurred_at']}  \n"
                f"Sumber: {row['source']}  \n"
                f"Confidence: {row['confidence']:.0%}"
            )
