@echo off
REM ===========================================================================
REM Classroom AI - Android APK Automated Build Script
REM ===========================================================================

echo [Classroom AI] Starting Android Build Process...

cd frontend

echo [Classroom AI] 1. Building React Production Assets with Vite...
call npm run build
if %errorlevel% neq 0 (
    echo [ERROR] Vite build failed!
    exit /b %errorlevel%
)

echo [Classroom AI] 2. Syncing Assets to Native Android Project...
call npx cap sync android
if %errorlevel% neq 0 (
    echo [ERROR] Capacitor sync failed!
    exit /b %errorlevel%
)

echo [Classroom AI] 3. Compiling Android Debug APK with Gradle...
cd android
call gradlew.bat assembleDebug
if %errorlevel% neq 0 (
    echo [ERROR] Gradle build failed! Ensure Android SDK & Java 17+ are installed.
    exit /b %errorlevel%
)

echo.
echo ===========================================================================
echo [SUCCESS] Android APK built successfully!
echo APK Location: frontend\android\app\build\outputs\apk\debug\app-debug.apk
echo ===========================================================================
cd ..\..
