import io, re
from io import BytesIO
import streamlit as st
from huggingface_hub import InferenceClient
import config
import requests

from groq2 import gen_response
MATH_system = "You are a math mastermind , 1) Solve with clear step-by-step reasoning 2) correct notation 3) a final answer 4) Verify when possible and mention an alternate method briefly if relevant."


CHAT_CSS = """
<style>
.wrap {max-height: 520px; overflow-y: auto; padding-right: 6px;}
.card{border:1px solid #e6e6e6;background:#fff;border-radius:10px;padding:14px 16px;margin:10px 0;
box-shadow:0 1px 2px rgba(0,0,0,0.04);}
.q{font-weight:700;color:#0a6ebd;margin-bottom:8px;}
.meta{display:inline-block;background:#FF9800;color:#fff;padding:2px 8px;border-radius:12px;font-size:12px;margin-left:8px}
.a{white-space:pre-wrap;color:#333;line-height:1.5;}
</style>"""

def export_txt(history):
    txt = "".join([f"Q{i}: {h['question']}\n A{i}: {h['answer']}\n\n" for i, h in enumerate(history, 1)])
    bio = io.BytesIO(txt.encode("utf-8")); bio.seek(0); return bio

def teaching_answer(q: str) -> str:
    return gen_response(q, temperature=0.3, max_tokens=1024)


def math_answer(q: str, level:str) -> str:
    prompt = f"{MATH_system}\n\nDifficulty: {level}\n\nMath Problem: {q}"
    return gen_response(prompt, temperature=0.1, max_tokens=1024)


def ATA():
    st.title("AI Teaching Assistant")
    st.session_state.setdefault("history_ata", [])
    c1, c2 = st.columns([1,2])

    if c1.button("Clear", key="c_ata"): st.session_state.history_ata = []; st.rerun()

    if st.session_state.history_ata:
        c2.download_button("Export", export_txt(st.session_state.history_ata), "AI_teaching_assistant_history.txt", "text/plain")
    q = st.text_input("Enter your question",key="q_ata")


    if st.button("Ask", key="a_ata"):
        if not q.strip(): st.warning("please enter a question.")
        else:
            with st.spinner("Thinking..."):
                st.session_state.history_ata.append({"question": q.strip() , "answer": teaching_answer(q.strip())})
            st.rerun()


    

    if not st.session_state.history_ata: return
    st.markdown(CHAT_CSS, unsafe_allow_html=True)
    html = '<div class="wrap">'
    for i ,qa in enumerate(st.session_state.history_ata, 1):
        html += f'<div class="card"><div class="q">Q{i}: {qa["question"]} </div><div class="a">{qa["answer"]}</div></div>'

    st.markdown(html + "</div>", unsafe_allow_html=True)


def RMM():
    st.title("Math mastermind")
    st.session_state.setdefault("history_mm", [])
    st.session_state.setdefault("k_mm", 0)
    c1, c2 = st.columns([1,2])
    if c1.button("Clear", key="c_mm"): st.session_state.history_mm = []; st.rerun()

    if st.session_state.history_mm:
        c2.download_button("Export", export_txt(st.session_state.history_mm), "Math_mastermind_history.txt", "text/plain")
    with st.form("mm_form", clear_on_submit=True):
        q = st.text_area("Math Problem: ", key=f"mm_{st.session_state.k_mm}")

        a , b = st.columns([3,1])

        go = a.form_submit_button("Solve", use_container_width=True)
        lvl = b.selectbox("Level", ["Basic", "Intermediate", "Advanced"], index=1)
        if go:
            if not q.strip(): st.warning("Please enter a problem.")
            else:
                with st.spinner("Solving..."):
                    ans = math_answer(q.strip(), lvl)
                st.session_state.history_mm.insert(0, {"question": q.strip(), "answer": ans, "difficulty": lvl})
                st.session_state.k_mm += 1
                st.rerun()

    if not st.session_state.history_mm: return
    st.markdown(CHAT_CSS, unsafe_allow_html=True)
    html = '<div class="wrap">'
    for i ,qa in enumerate(st.session_state.history_mm, 1):
        html += (f'<div class="card"><div class="q">Q{i}: {qa["question"]}'
                 f'span_class="meta">{qa["difficulty"]}</span<</div>'
                 f'<div class="a">{qa["answer"]}</div></div>')
        
    st.markdown(html + "</div>", unsafe_allow_html=True)


def run_img_gen():
    import io
    from PIL import Image

    
    FAU = "https://filters-zeta.vercel.app/api/filter"

    # ✅ Use stable working model

    IMG_MODEL = "black-forest-labs/FLUX.1-schnell"

    img_client = InferenceClient(config.HF_API_KEY)

    st.title("Safe AI image generator")

    def is_prompt_safe(prompt: str):
        try:
            response = requests.post(FAU, 
                                     json={"text": prompt},
                                     timeout=10
                                     )
            
            if response.status_code != 200:
                return False, f"Filter API error: {response.status_code}"
            
            data = response.json()

            if data.get("ok") is True:
                return True, None
            else:
                return False, data.get("reason", "Unsafe prompt")
            

        except Exception as e:
            return False, f"Filter Error: {e}"
        

    def generate_image(prompt: str):
        safe, err = is_prompt_safe(prompt)

        if not safe:
            return None, err
        
        try:
            result = img_client.text_to_image(
                prompt=prompt,
                model=IMG_MODEL
            )

            if isinstance(result, bytes):
                image = Image.open(io.BytesIO(result))

            else:
                image = result
            return image, None
        
        except Exception as e:
            return None, f"Generation Error: {e}"
        

    with st.form("img_form"):
        prompt = st.text_area("Enter Image Description: ", height=120)
        submit = st.form_submit_button("Generate Image", use_container_width=True)

    if submit:
        if not prompt.strip():
            st.warning("Please enter a prompt.")

        else:
            with st.spinner("Generating image..."):
                image, error = generate_image(prompt.strip())
            if error:
                st.error(error)

            else:
                st.image(image, use_container_width=True)
                st.session_state.generated_image = image



    if "generated_image" in st.session_state:
        image = st.session_state.generated_image
        buf = io.BytesIO()
        image.save(buf, format="PNG")

        st.download_button(
                           "Download Image",
                           buf.getvalue(),
                           "generated_image.png",
                           "image/png"
        )
        
def main():
    st.sidebar.title("Choose AI Feature")
    opt = st.sidebar.selectbox("", ["AI Teaching Assistant", "Math Mastermind", "Safe Image Generator"])

    if opt== "AI Teaching Assistant": ATA()
    elif opt == "Math Mastermind": RMM()
    elif opt == "Safe Image Generator": run_img_gen()


if __name__ == "__main__":
    main()