# SECURECAM — ML-Powered Security Camera

An AI-powered security monitoring web application built using **Python, FastAPI, and YOLO object detection**. SECURECAM provides a web interface for running object detection using a custom-trained model.

---

## 📸 Screenshots

<!-- Replace the image paths below with your uploaded screenshot paths. -->

### Home Page

![SECURECAM Home Page](Screenshots/home1.png)

### Object Detection Interface

![Object Detection Interface](Screenshots/home.png)

### Detection Results

![Detection Results](Screenshots/results.png)

---

## 🚀 Features

- **YOLO-based Detection:** Uses a custom-trained YOLO model for object detection.
- **FastAPI Backend:** Provides a lightweight Python API.
- **Web Interface:** Simple browser-based interface built with HTML, CSS, and JavaScript.
- **Custom Model Support:** Uses trained model weights stored in `best.pt`.
- **Real-Time Processing Support:** Designed for camera-based detection, depending on the configured input source.
- **REST API:** FastAPI endpoints with interactive API documentation.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| FastAPI | API and web server |
| Ultralytics YOLO | Object detection |
| OpenCV | Image and video processing |
| HTML, CSS, JavaScript | Frontend |
| Uvicorn | ASGI server |

---

## 📂 Project Structure

```text
SECURECAM/
│
├── static/
│   └── index.html
├── streamlit_app.py
│
├── runs/
│   └── detect/
│       └── sixray_model/
│           └── weights/
│               └── best.pt
│
├── screenshots/
│   ├── homepage.png
│   ├── detection.png
│   └── results.png
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/HarshuPandhare/SECURECAM.git
cd SECURECAM
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

To run the existing FastAPI website:

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

To run the Streamlit interface:

```bash
python -m streamlit run streamlit_app.py
```

### 5. Open the Website

Visit:

```text
http://127.0.0.1:8000
```

FastAPI documentation:

```text
http://127.0.0.1:8000/docs
```

---

## 🧠 Model Information

SECURECAM uses a custom-trained YOLO model.

- **Model file:** `best.pt`
- **Framework:** Ultralytics YOLO
- **Purpose:** Object detection using the trained model.

Place the trained weights at the path expected by `app.py`. Update the model path in the application if your directory structure differs.

---

## 🌐 Deploy on Streamlit Community Cloud

The repository includes a Streamlit interface in `streamlit_app.py`. The existing FastAPI app remains available separately.

1. Make sure `streamlit_app.py`, `requirements.txt`, and `runs/detect/sixray_model/weights/best.pt` are present at those paths in your GitHub repository. The model file is required for detection; it is about 16 MB and must be committed (it is explicitly unignored in `.gitignore`).
2. Push the project to GitHub. If starting from this downloaded folder, create a GitHub repository and upload/push these project files; the folder currently has no Git metadata.
3. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub and select **Create app**.
4. Choose the repository, branch (usually `main`), and main file path `streamlit_app.py`. Select Python 3.11 in the advanced settings, then deploy.
5. On first startup, Streamlit installs the packages from `requirements.txt` and loads the model. CPU inference may take a little time.

To run it locally:

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Do not select `app.py` as the Streamlit main file: it is the existing FastAPI server entry point, not a Streamlit app.

---

## 🔮 Future Improvements

- Live camera stream integration
- Detection history and event logging
- Security alerts and notifications
- Dashboard for monitoring detection activity
- User authentication and access control
- Cloud-based monitoring and storage

---

## 👨‍💻 Author

**Harshvardhan Pandhare**

GitHub: [@HarshuPandhare](https://github.com/HarshuPandhare)

---

## 📄 License

This project is intended for educational and development purposes. Add a license file if you want to specify the terms under which others may use or modify this project.
