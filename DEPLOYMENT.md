# Classroom AI - Cross-Platform Deployment & Architecture Guide

A production-grade, responsive, cross-platform classroom behavior detection and student analytics platform.

Classroom AI runs seamlessly across:
- **Web Browsers**: Chrome, Edge, Safari, Firefox on Desktop, Laptop, and Tablet.
- **Installable PWA**: Instant desktop/mobile installation with offline asset caching and service worker support.
- **Android Mobile Application**: Native APK generated via Capacitor with hardware camera and network permissions.
- **Windows Application**: Installable as a standalone Windows app via Microsoft Edge / Chrome PWA or Tauri/Electron.
- **Cloud Infrastructure**: Scalable containerized deployment on AWS, DigitalOcean, Render, or Railway with PostgreSQL, Docker Compose, and Nginx reverse proxy.

---

## 1. System Architecture

```
                  +----------------------------------------------+
                  |         Unified Frontend Clients             |
                  |  - Web Browser (Desktop / Laptop / Tablet)   |
                  |  - Android Native App (Capacitor)            |
                  |  - Windows Standalone PWA                    |
                  +-----------------------+----------------------+
                                          |
                                          | HTTPS / REST / WebRTC / WS
                                          v
                  +----------------------------------------------+
                  |           Nginx Reverse Proxy                |
                  |   - SSL / Let's Encrypt Termination          |
                  |   - Static PWA Caching & Compression         |
                  |   - API Routing to Backend                   |
                  +-----------------------+----------------------+
                                          |
                                          | Internal Port 8000
                                          v
                  +----------------------------------------------+
                  |        FastAPI Central Backend Engine        |
                  |   - YOLOv8 Custom Classroom Behavior Model   |
                  |   - ByteTrack Multi-Student Tracking         |
                  |   - Heuristic Kinematic Pose Fusion          |
                  |   - JWT Authentication & RBAC                |
                  +-----------------------+----------------------+
                                          |
                                          | SQL / WAL
                                          v
                  +----------------------------------------------+
                  |               Central Database               |
                  |   - PostgreSQL (Cloud Production)            |
                  |   - SQLite WAL (Local / Development)         |
                  +----------------------------------------------+
```

---

## 2. Cross-Platform Applications

### A. Android Mobile Application

The Android project is powered by Capacitor, allowing complete reuse of the high-performance React UI, camera capture, and WebRTC streaming components.

- **Source Location**: `frontend/android/`
- **Application ID**: `com.classroomai.app`
- **Permissions Configured** (`AndroidManifest.xml`):
  - `CAMERA` and camera autofocus features for real-time mobile detection.
  - `INTERNET` and `ACCESS_NETWORK_STATE` for college Wi-Fi, home Wi-Fi, and mobile data switching.
  - Media read permissions for uploading classroom video files directly from mobile storage.

#### Building Debug / Release APK:
Run the provided automated script:
```bat
build_apk.bat
```
Or run the commands manually:
```bash
cd frontend
npm run build
npx cap sync android
cd android
./gradlew assembleDebug
```
The resulting APK is generated at:
```
frontend/android/app/build/outputs/apk/debug/app-debug.apk
```

#### Installing on Android Phone:
1. Transfer `app-debug.apk` to your phone via USB, Google Drive, WhatsApp, or local network.
2. Enable **Install from Unknown Sources** in Android Settings.
3. Tap the file to install **Classroom AI**.

---

### B. Windows Desktop Application & PWA

Classroom AI includes a Web App Manifest (`manifest.webmanifest`) and Service Worker (`sw.js`).

#### Installation Steps:
1. Open Google Chrome or Microsoft Edge on Windows 10/11.
2. Navigate to your deployed domain or `http://localhost:5173`.
3. Click the **Install Classroom AI** icon in the browser address bar (top right) or press **Menu -> Apps -> Install this site as an app**.
4. Classroom AI launches in a standalone window with taskbar integration, window resizing, and native shortcuts.

---

## 3. Cloud Deployment (Docker & Nginx)

### Prerequisites
- A cloud server (DigitalOcean Droplet, AWS EC2, Linode, or Hetzner VPS) running Ubuntu 22.04 LTS or Debian.
- Docker and Docker Compose installed.
- A registered domain name (e.g., `classroomai.com` or subdomain `app.classroomai.com`).

### Deployment Steps

1. **Clone repository onto the server**:
   ```bash
   git clone https://github.com/your-username/classroom_behaviour_detection.git
   cd classroom_behaviour_detection
   ```

2. **Configure Environment Variables**:
   ```bash
   cp .env.example .env
   nano .env
   ```
   Set strong passwords for `CBD_JWT_SECRET` and `POSTGRES_PASSWORD`.

3. **Build and Start Containers with Docker Compose**:
   ```bash
   docker compose up -d --build
   ```

4. **Verify Running Containers**:
   ```bash
   docker compose ps
   ```
   You should see:
   - `classroom_ai_db` (PostgreSQL 15)
   - `classroom_ai_backend` (FastAPI + YOLOv8)
   - `classroom_ai_frontend` (Nginx + React PWA)

5. **SSL Certificate with Let's Encrypt (Certbot)**:
   ```bash
   sudo apt-get install certbot python3-certbot-nginx
   sudo certbot --nginx -d yourdomain.com
   ```

---

## 4. Multi-Network Compatibility (Wi-Fi, 4G/5G, Hotspot)

To ensure the application functions across different networks (college Wi-Fi, home broadband, cellular data):
1. **Public Cloud Endpoint**: Deploying to a public VPS with a domain ensures clients never fail due to local NAT or private IP boundaries.
2. **Dynamic Base URL**: In `frontend/src/services/api.js`, the app automatically resolves the API endpoint regardless of whether it is running in a browser, inside Capacitor, or on a local network.
3. **CORS Regex**: `backend/main.py` is configured with wildcard and LAN regex matching, preventing CORS blocking across subnets.

---

## 5. Local Development & Verification

### Running the Backend:
```powershell
.\.venv\Scripts\Activate.ps1
$env:YOLO_CONFIG_DIR="$PWD"
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### Running the Frontend:
```powershell
cd frontend
npm run dev -- --host 0.0.0.0 --port 5173
```

### Running Automated Test Suite:
```powershell
python test_all.py
```
*Current test results: 14/14 tests passing.*
