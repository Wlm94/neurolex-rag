@echo off
chcp 65001 >nul
title NeuroLex RAG - Lanceur
cd /d "%~dp0"

echo =====================================================
echo    DEMARRAGE AUTOMATIQUE DE NEUROLEX RAG
echo =====================================================

:: 1. Verification d'Ollama (port 11434)
echo [1/3] Verification du serveur local Ollama (port 11434)...
curl -s http://127.0.0.1:11434/api/tags >nul 2>&1
if %errorlevel% equ 0 (
    echo       -^> Ollama est deja actif.
) else (
    echo       -^> Lancement d'Ollama en arriere-plan...
    start "" /B ollama serve >nul 2>&1
    timeout /t 3 /nobreak >nul
)

:: 2. Verification / Lancement de l'API FastAPI (port 8000)
echo [2/3] Verification de l'API REST FastAPI (port 8000)...
curl -s http://127.0.0.1:8000/status >nul 2>&1
if %errorlevel% equ 0 (
    echo       -^> API FastAPI deja en ligne.
    goto :start_streamlit
)

echo       -^> Demarrage d'Uvicorn dans une fenetre dediee...
start "NeuroLex API (FastAPI)" cmd /k "call .venv\Scripts\activate.bat && uvicorn src.api:app --host 127.0.0.1 --port 8000"

echo       -^> Attente du chargement du modele d'embeddings...
set /a count=0
:wait_api
timeout /t 1 /nobreak >nul
curl -s http://127.0.0.1:8000/status >nul 2>&1
if %errorlevel% equ 0 (
    echo       -^> API FastAPI prete !
    goto :start_streamlit
)
set /a count+=1
if %count% lss 30 goto :wait_api
echo       [!] L'API met plus de temps que prevu, ouverture de Streamlit quand meme...

:start_streamlit
:: 3. Lancement de Streamlit (port 8501)
echo [3/3] Ouverture de l'interface web Streamlit (http://localhost:8501)...
call .venv\Scripts\activate.bat
streamlit run src/app_ui.py
pause