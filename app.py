import streamlit as st
import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

# Paste your actual path here from Step 3
SAVE_PATH = "knkarthick/meeting-summary-samsum"

# M1 Mac: use MPS if available, else CPU
device = (
    torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
)
print("Using device:", device)

st.set_page_config(page_title="MinuteMaster AI", page_icon="🎙️")
st.title("🎙️ MinuteMaster AI")
st.caption("Fine-tuned T5 · Running on Apple Silicon")

@st.cache_resource
def load_model():
    tok = AutoTokenizer.from_pretrained(SAVE_PATH)
    mdl = T5ForConditionalGeneration.from_pretrained(SAVE_PATH)
    mdl = mdl.to(device)
    mdl.eval()
    return tok, mdl

with st.spinner("Loading model..."):
    tok, mdl = load_model()

transcript = st.text_area("Paste Meeting Transcript Here", height=300,
                           placeholder="e.g. John: Let's discuss the Q3 budget...")
max_len = st.slider("Max Summary Length", 50, 300, 150)
beams = st.slider("Beam Search Width", 1, 8, 4)

if st.button("Generate Summary", type="primary"):
    if not transcript.strip():
        st.warning("Please enter a transcript first.")
    else:
        with st.spinner("Summarizing..."):
            inputs = tok(
                "summarize: " + transcript[:4000],
                return_tensors="pt",
                max_length=512,
                truncation=True
            )
            # Move inputs to same device as model
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                out = mdl.generate(
                    **inputs,
                    max_length=max_len,
                    num_beams=beams,
                    early_stopping=True,
                    no_repeat_ngram_size=3
                )
            summary = tok.decode(out[0], skip_special_tokens=True)
        st.subheader("📋 Summary")
        st.success(summary)