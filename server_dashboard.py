import streamlit as st
import subprocess
import time

st.title("🧠 Federated Learning Server")

if "running" not in st.session_state:
    st.session_state.running = False

if st.button("Start Server"):
    st.session_state.running = True

log_box = st.empty()

if st.session_state.running:
    st.write("Server is running...")

    process = subprocess.Popen(
        ["python", "server.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    logs = ""

    while True:
        line = process.stdout.readline()
        if not line:
            break
        logs += line
        log_box.text(logs)
        time.sleep(0.1)