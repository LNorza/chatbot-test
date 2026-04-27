# Shim para correr `uvicorn main:app --reload` desde el directorio backend/.
# El punto de entrada real es app/main.py.
from app.main import app
