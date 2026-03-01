@echo off
chcp 65001 > nul
echo Starting 09_AcademicSuccess_CLS on port 8509...
cd /d "C:\Users\Yusuf\Veri Bilimi Projeleri\Homework\KagglePro_v2\09_AcademicSuccess_CLS"
streamlit run streamlit_app.py --server.port=8509 --server.headless false
pause
