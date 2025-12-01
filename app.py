import streamlit as st
import cv2
import face_recognition
import numpy as np
import pickle
import os
import av
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# --- KONFIGURASI FILE DATABSE ---
DB_FILE = 'face_encodings.pickle'

# --- FUNGSI UTILITY ---
def load_encodings():
    """Memuat data wajah yang tersimpan."""
    if not os.path.exists(DB_FILE):
        return {}
    with open(DB_FILE, 'rb') as f:
        try:
            return pickle.load(f)
        except:
            return {}

def save_encodings(data):
    """Menyimpan data wajah ke file pickle."""
    with open(DB_FILE, 'wb') as f:
        pickle.dump(data, f)

# --- CLASS PEMROSES VIDEO REALTIME ---
class VideoProcessor:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        
        # Load database saat inisialisasi
        db = load_encodings()
        self.known_face_encodings = list(db.values())
        self.known_face_names = list(db.keys())

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        
        # Optimasi: Kecilkan ukuran gambar untuk mempercepat proses (0.25x)
        small_frame = cv2.resize(img, (0, 0), fx=0.25, fy=0.25)
        # Convert BGR (OpenCV) ke RGB (face_recognition)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB) # Diperbaiki untuk kompatibilitas

        # Deteksi wajah
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        face_names = []
        for face_encoding in face_encodings:
            # Cek kecocokan
            matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding)
            name = "Unknown"

            # Gunakan jarak terkecil untuk akurasi terbaik
            face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = self.known_face_names[best_match_index]

            face_names.append(name)

        # Gambar kotak dan nama
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            # Skala kembali posisi kotak ke ukuran asli (dikali 4)
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            # Gambar kotak
            cv2.rectangle(img, (left, top), (right, bottom), (0, 255, 0), 2)
            
            # Label Nama
            cv2.rectangle(img, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(img, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- UI UTAMA STREAMLIT ---
st.set_page_config(page_title="Face Recognition App", layout="centered")
st.title("👤 Sistem Absensi Face Recognition")

menu = ["Daftar Wajah Baru", "Absensi / Deteksi Realtime"]
choice = st.sidebar.selectbox("Menu", menu)

if choice == "Daftar Wajah Baru":
    st.header("Pendaftaran Wajah Baru")
    st.write("Upload foto wajah jelas (satu orang) untuk didaftarkan ke database.")

    name_input = st.text_input("Masukkan Nama Orang:")
    uploaded_file = st.file_uploader("Upload Foto Wajah", type=['jpg', 'jpeg', 'png'])

    if st.button("Simpan Data") and uploaded_file is not None and name_input:
        with st.spinner('Sedang memproses wajah...'):
            try:
                # Load gambar yang diupload
                image = face_recognition.load_image_file(uploaded_file)
                
                # Encode wajah
                # Ambil encoding pertama (asumsi cuma 1 wajah di foto upload)
                encodings = face_recognition.face_encodings(image)
                
                if len(encodings) > 0:
                    face_encoding = encodings[0]
                    
                    # Simpan ke database
                    db = load_encodings()
                    db[name_input] = face_encoding
                    save_encodings(db)
                    
                    st.success(f"Berhasil! Wajah '{name_input}' telah tersimpan.")
                else:
                    st.error("Wajah tidak terdeteksi pada foto. Gunakan foto yang lebih jelas.")
            
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")

elif choice == "Absensi / Deteksi Realtime":
    st.header("Kamera Deteksi Wajah")
    st.write("Pastikan memberikan izin akses kamera pada browser.")
    
    # Cek apakah database kosong
    db = load_encodings()
    if not db:
        st.warning("Database wajah kosong. Silakan daftar dulu di menu 'Daftar Wajah Baru'.")
    else:
        st.info("Kamera aktif. Wajah yang dikenali akan diberi label nama.")
        # Menjalankan WebRTC Streamer
        webrtc_streamer(
            key="face-detection",
            video_processor_factory=VideoProcessor,
            rtc_configuration={
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            },
            media_stream_constraints={"video": True, "audio": False} # Matikan audio biar ringan
        )