import os
import gradio as gr
from google import genai
import textwrap

# Load Gemini API Key (from Hugging Face Secrets)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

if not GEMINI_API_KEY:

    raise RuntimeError("❌ GEMINI_API_KEY not found. Please add it in Hugging Face Space secrets.")
# Initialize Gemini client

client = genai.Client(api_key=GEMINI_API_KEY)
# Supported languages
LANGUAGES = {

    "English 🇬🇧": "English",

    "Roman Urdu 🇵🇰": "Roman Urdu",

    "Urdu (اردو) 🇵🇰": "Urdu",

    "Hindi 🇮🇳": "Hindi",

    "Arabic (العربية) 🇸🇦": "Arabic",

    "Spanish (Español) 🇪🇸": "Spanish"

}



# Base prompt (will be localized)

PROMPT_TEMPLATE = textwrap.dedent("""\

You are a helpful medical assistant.

The user will give some symptoms.

You must:

1. Suggest 1–3 possible diseases or health conditions.

2. Explain each in simple {language}.

3. Give basic treatment or management steps.

4. Add a short disclaimer that this is not a medical diagnosis.



Keep the answer short, easy to understand, and written in {language}.



User symptoms: {symptoms}

""")



def predict(symptoms, language_choice):

    symptoms = symptoms.strip()

    if not symptoms:

        return "⚠️ Please enter your symptoms first."



    language = LANGUAGES.get(language_choice, "English")



    try:

        prompt = PROMPT_TEMPLATE.format(symptoms=symptoms, language=language)

        response = client.models.generate_content(

            model="gemini-2.5-flash",

            contents=prompt

        )



        # Extract text safely

        output_text = ""

        if hasattr(response, "text") and response.text:

            output_text = response.text

        else:

            try:

                cand = response.candidates[0]

                if hasattr(cand, "content") and hasattr(cand.content, "parts"):

                    for part in cand.content.parts:

                        if getattr(part, "text", None):

                            output_text += part.text

            except Exception:

                output_text = str(response)



        # Add disclaimer if not included

        if "diagnosis" not in output_text.lower() and "تشخیص" not in output_text:

            output_text += "\n\n⚕️ *Disclaimer: This is not a medical diagnosis. Please consult a doctor for professional advice.*"



        return output_text



    except Exception as e:

        return f"❌ Error: {e}\n\nPlease check your API key or internet connection."



# 🌍 Gradio UI

with gr.Blocks(title="Smart Health Prediction - Multilingual") as demo:

    gr.Markdown("""

    # 🌐 Smart Health Prediction (Multilingual)

    Enter your symptoms and choose your preferred language.  

    This AI suggests possible conditions and treatments — **not a diagnosis**.

    """)



    with gr.Row():

        lang_dropdown = gr.Dropdown(

            label="Select Language",

            choices=list(LANGUAGES.keys()),

            value="English 🇬🇧"

        )



    symptoms_input = gr.Textbox(

        label="Enter your symptoms (e.g., fever, sore throat, chest pain)",

        placeholder="Type your symptoms here...",

        lines=3

    )



    submit_button = gr.Button("🔍 Submit")

    result_box = gr.Textbox(label="AI Response", lines=10, interactive=False)



    submit_button.click(fn=predict, inputs=[symptoms_input, lang_dropdown], outputs=result_box)



# Run app

if __name__ == "__main__":

    demo.launch(server_name="0.0.0.0", server_port=7860)