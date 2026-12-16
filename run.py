"""Start the web app:  python run.py   then open http://127.0.0.1:5001"""
from app import create_app

app = create_app()

if __name__ == "__main__":
    # Port 5001 because macOS uses port 5000 for AirPlay Receiver.
    app.run(host="127.0.0.1", port=5001, debug=True, use_reloader=False)
